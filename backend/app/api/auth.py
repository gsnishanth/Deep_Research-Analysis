import asyncio
import hashlib
import hmac
import logging
import re
import secrets
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pymongo.errors import DuplicateKeyError

from app.core.config import settings
from app.core.database import get_database
from app.models.auth import EmailCodeVerification, EmailPasswordRequest, SignupCodeRequest

router = APIRouter(prefix="/api/auth", tags=["Authentication"])
logger = logging.getLogger(__name__)

CODE_TTL = timedelta(minutes=10)
CODE_RESEND_DELAY = timedelta(seconds=60)
CODE_REQUESTS_PER_HOUR = 5
MAX_CODE_ATTEMPTS = 5
PASSWORD_ITERATIONS = 600_000
LOGIN_FAILURE_WINDOW = timedelta(minutes=15)
LOGIN_LOCKOUT = timedelta(minutes=15)
MAX_LOGIN_FAILURES = 5


def _normalize_email(value: str) -> str:
    email = value.strip().lower()
    if not re.fullmatch(r"[^@\s]+@gmail\.com", email):
        raise HTTPException(
            status_code=422,
            detail="This email address isn't supported.",
        )
    return email


def _require_secret() -> bytes:
    if len(settings.AUTH_SECRET_KEY) < 32:
        raise HTTPException(
            status_code=503,
            detail="Email sign-in is unavailable: set AUTH_SECRET_KEY to at least 32 random characters in backend/.env.",
        )
    return settings.AUTH_SECRET_KEY.encode("utf-8")


def _database():
    database = get_database()
    if database is None:
        raise HTTPException(status_code=503, detail="Database is not connected.")
    return database


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


async def _ensure_indexes(database) -> None:
    await database["email_login_challenges"].create_index("email", unique=True)
    await database["email_login_challenges"].create_index("expires_at", expireAfterSeconds=0)
    await database["auth_sessions"].create_index("token_hash", unique=True)
    await database["auth_sessions"].create_index("expires_at", expireAfterSeconds=0)
    await database["users"].create_index("email", unique=True)
    await database["auth_login_limits"].create_index("email", unique=True)
    await database["auth_login_limits"].create_index("expires_at", expireAfterSeconds=0)
    await database["auth_email_code_limits"].create_index("email", unique=True)
    await database["auth_email_code_limits"].create_index("expires_at", expireAfterSeconds=0)


def _code_digest(email: str, code: str) -> str:
    secret = _require_secret()
    payload = f"{email}:{code}".encode("utf-8")
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def _hash_password(password: str) -> dict[str, str | int]:
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return {
        "password_salt": salt.hex(),
        "password_hash": password_hash.hex(),
        "password_iterations": PASSWORD_ITERATIONS,
    }


def _verify_password(password: str, salt_hex: str, expected_hash: str, iterations: int) -> bool:
    try:
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hash)
    except ValueError:
        return False
    if iterations != PASSWORD_ITERATIONS or len(salt) != 16 or len(expected) != 32:
        return False
    actual = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual, expected)


async def _record_login_failure(database, email: str, now: datetime) -> None:
    attempts = database["auth_login_limits"]
    previous = await attempts.find_one({"email": email})
    if previous:
        started = previous.get("window_started_at")
        within_window = started and now - _as_utc(started) < LOGIN_FAILURE_WINDOW
        count = previous.get("failures", 0) + 1 if within_window else 1
    else:
        count = 1
    await attempts.update_one(
        {"email": email},
        {
            "$set": {
                "email": email,
                "failures": count,
                "window_started_at": now if count == 1 else previous.get("window_started_at"),
                "locked_until": now + LOGIN_LOCKOUT if count >= MAX_LOGIN_FAILURES else None,
                "expires_at": now + LOGIN_FAILURE_WINDOW + LOGIN_LOCKOUT,
            }
        },
        upsert=True,
    )


def _send_code_email(email: str, code: str) -> None:
    message = EmailMessage()
    message["Subject"] = "Verify your Deep Research account"
    message["From"] = settings.SMTP_FROM_EMAIL
    message["To"] = email
    message.set_content(
        f"Your email verification code is {code}.\n\n"
        "It expires in 10 minutes. If you did not request this code, you can ignore this message."
    )

    timeout = 15
    if settings.SMTP_USE_SSL:
        with smtplib.SMTP_SSL(
            settings.SMTP_HOST,
            settings.SMTP_PORT,
            timeout=timeout,
            context=ssl.create_default_context(),
        ) as server:
            if settings.SMTP_USERNAME:
                server.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD)
            server.send_message(message)
        return

    with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=timeout) as server:
        use_starttls = settings.SMTP_USE_STARTTLS
        if settings.SMTP_USE_TLS is not None:
            use_starttls = settings.SMTP_USE_TLS
        if use_starttls:
            server.starttls(context=ssl.create_default_context())
        if settings.SMTP_USERNAME:
            server.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD)
        server.send_message(message)


def _smtp_is_configured() -> bool:
    return bool(
        settings.SMTP_HOST
        and settings.SMTP_FROM_EMAIL
        and (bool(settings.SMTP_USERNAME) == bool(settings.SMTP_PASSWORD))
    )


async def _authenticate_password(database, email: str, password: str) -> dict:
    now = datetime.now(timezone.utc)
    login_limits = database["auth_login_limits"]
    previous_failure = await login_limits.find_one({"email": email})
    locked_until = previous_failure.get("locked_until") if previous_failure else None
    if locked_until and _as_utc(locked_until) > now:
        raise HTTPException(
            status_code=429,
            detail="Too many sign-in attempts. Try again in 15 minutes.",
        )

    user = await database["users"].find_one({"email": email})
    valid_password = await asyncio.to_thread(
        _verify_password,
        password,
        user.get("password_salt") if user else "00" * 16,
        user.get("password_hash") if user else "00" * 32,
        user.get("password_iterations", PASSWORD_ITERATIONS) if user else PASSWORD_ITERATIONS,
    )
    if not user or not user.get("password_hash") or not valid_password:
        await _record_login_failure(database, email, now)
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    await login_limits.delete_one({"email": email})
    return user


async def _create_session(database, user: dict, now: datetime) -> dict:
    if settings.AUTH_SESSION_DAYS < 1:
        raise HTTPException(status_code=503, detail="AUTH_SESSION_DAYS must be at least one.")
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    await database["auth_sessions"].insert_one(
        {
            "token_hash": token_hash,
            "email": user["email"],
            "created_at": now,
            "expires_at": now + timedelta(days=settings.AUTH_SESSION_DAYS),
        }
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": settings.AUTH_SESSION_DAYS * 24 * 60 * 60,
        "user": {
            "email": user["email"],
            "display_name": user.get("display_name", user["email"]),
        },
    }


@router.post("/signup/request-code")
async def request_signup_code(request: SignupCodeRequest):
    """Send a verification code for a new account after validating both passwords."""
    email = _normalize_email(request.email)
    if request.password != request.confirm_password:
        raise HTTPException(status_code=422, detail="The passwords do not match.")
    secret = _require_secret()
    if not _smtp_is_configured():
        raise HTTPException(
            status_code=503,
            detail="Email verification is unavailable: configure SMTP_HOST, SMTP_FROM_EMAIL, and matching SMTP credentials in backend/.env.",
        )

    database = _database()
    await _ensure_indexes(database)
    existing_user = await database["users"].find_one({"email": email})
    if existing_user and existing_user.get("password_hash"):
        raise HTTPException(status_code=409, detail="An account already exists. Choose Sign in.")

    now = datetime.now(timezone.utc)
    code_limits = database["auth_email_code_limits"]
    previous_request = await code_limits.find_one({"email": email})
    if previous_request:
        requested_at = previous_request.get("requested_at")
        if requested_at and now - _as_utc(requested_at) < CODE_RESEND_DELAY:
            raise HTTPException(
                status_code=429,
                detail="Wait 60 seconds before requesting another verification code.",
            )
        hour_started_at = previous_request.get("hour_started_at")
        if hour_started_at and now - _as_utc(hour_started_at) < timedelta(hours=1):
            request_count = previous_request.get("request_count", 1) + 1
            if request_count > CODE_REQUESTS_PER_HOUR:
                raise HTTPException(
                    status_code=429,
                    detail="Too many verification codes requested. Try again in an hour.",
                )
        else:
            hour_started_at = now
            request_count = 1
    else:
        hour_started_at = now
        request_count = 1
    await code_limits.update_one(
        {"email": email},
        {
            "$set": {
                "email": email,
                "requested_at": now,
                "hour_started_at": hour_started_at,
                "request_count": request_count,
                "expires_at": now + timedelta(hours=2),
            }
        },
        upsert=True,
    )

    password_credentials = await asyncio.to_thread(_hash_password, request.password)
    challenges = database["email_login_challenges"]
    code = f"{secrets.randbelow(1_000_000):06d}"
    digest = hmac.new(
        secret,
        f"{email}:{code}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    await challenges.update_one(
        {"email": email},
        {
            "$set": {
                "email": email,
                "password_credentials": password_credentials,
                "code_digest": digest,
                "requested_at": now,
                "expires_at": now + CODE_TTL,
                "attempts": 0,
            }
        },
        upsert=True,
    )
    try:
        await asyncio.to_thread(_send_code_email, email, code)
    except (OSError, smtplib.SMTPException, ValueError):
        logger.exception("Failed to deliver email verification code.")
        await challenges.delete_one({"email": email, "code_digest": digest})
        raise HTTPException(
            status_code=503,
            detail="Could not deliver the verification email. Check the SMTP configuration and try again.",
        )

    return {"message": "If this address can receive email, a verification code has been sent."}


@router.post("/verify-code")
async def verify_email_code(request: EmailCodeVerification):
    email = _normalize_email(request.email)
    digest = _code_digest(email, request.code)
    database = _database()
    await _ensure_indexes(database)
    challenges = database["email_login_challenges"]
    now = datetime.now(timezone.utc)
    challenge = await challenges.find_one({"email": email})
    if (
        not challenge
        or not challenge.get("expires_at")
        or _as_utc(challenge["expires_at"]) <= now
    ):
        if challenge:
            await challenges.delete_one({"email": email})
        raise HTTPException(status_code=400, detail="The verification code is invalid or expired.")

    if challenge.get("attempts", 0) >= MAX_CODE_ATTEMPTS:
        await challenges.delete_one({"email": email})
        raise HTTPException(status_code=429, detail="Too many incorrect codes. Request a new verification code.")

    if not hmac.compare_digest(challenge.get("code_digest", ""), digest):
        await challenges.update_one(
            {"email": email, "code_digest": challenge.get("code_digest")},
            {"$inc": {"attempts": 1}},
        )
        if challenge.get("attempts", 0) + 1 >= MAX_CODE_ATTEMPTS:
            await challenges.delete_one({"email": email})
        raise HTTPException(status_code=400, detail="The verification code is invalid or expired.")

    users = database["users"]
    user = await users.find_one({"email": email})
    if user and user.get("password_hash"):
        await challenges.delete_one({"email": email, "code_digest": digest})
        raise HTTPException(
            status_code=409,
            detail="An account already exists. Choose Sign in.",
        )

    consumed = await challenges.delete_one(
        {
            "email": email,
            "code_digest": digest,
            "expires_at": {"$gt": now},
            "attempts": {"$lt": MAX_CODE_ATTEMPTS},
        }
    )
    if consumed.deleted_count != 1:
        raise HTTPException(status_code=400, detail="The verification code is invalid or expired.")

    if user:
        await users.update_one(
            {"email": email},
            {"$set": challenge["password_credentials"]},
        )
    else:
        try:
            await users.insert_one({
                "email": email,
                "display_name": email.split("@", 1)[0],
                "created_at": now,
                **challenge["password_credentials"],
            })
        except DuplicateKeyError:
            raise HTTPException(
                status_code=409,
                detail="An account already exists. Choose Sign in.",
            )
        user = await users.find_one({"email": email})
    if not user:
        raise HTTPException(status_code=503, detail="Could not create or load the user account.")

    return await _create_session(database, user, now)


@router.post("/signin")
async def sign_in(request: EmailPasswordRequest):
    email = _normalize_email(request.email)
    _require_secret()
    database = _database()
    await _ensure_indexes(database)
    user = await _authenticate_password(database, email, request.password)
    return await _create_session(database, user, datetime.now(timezone.utc))


async def require_current_user(authorization: Optional[str] = Header(default=None)) -> dict:
    _require_secret()
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Sign in to continue.")

    database = _database()
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    session = await database["auth_sessions"].find_one({"token_hash": token_hash})
    now = datetime.now(timezone.utc)
    if (
        not session
        or not session.get("expires_at")
        or _as_utc(session["expires_at"]) <= now
    ):
        if session:
            await database["auth_sessions"].delete_one({"token_hash": token_hash})
        raise HTTPException(status_code=401, detail="Your session expired. Sign in again.")

    user = await database["users"].find_one({"email": session["email"]})
    if not user:
        raise HTTPException(status_code=401, detail="Your account is unavailable. Sign in again.")
    return {"email": user["email"], "display_name": user.get("display_name", user["email"])}


@router.get("/me")
async def get_current_user(user: dict = Depends(require_current_user)):
    return user


@router.post("/logout", status_code=204)
async def logout_current_user(authorization: Optional[str] = Header(default=None)):
    user = await require_current_user(authorization)
    if authorization is None:
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    token = authorization.removeprefix("Bearer ").strip()
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    await _database()["auth_sessions"].delete_one(
        {"token_hash": token_hash, "email": user["email"]}
    )
