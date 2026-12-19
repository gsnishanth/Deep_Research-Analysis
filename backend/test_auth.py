import hashlib
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from app.api import auth
from app.models.auth import EmailCodeVerification, EmailPasswordRequest, SignupCodeRequest


class FakeCollection:
    def __init__(self):
        self.documents = []

    async def create_index(self, *_args, **_kwargs):
        return None

    def _matches(self, document, query):
        for key, expected in query.items():
            actual = document.get(key)
            if isinstance(expected, dict):
                if "$gt" in expected and not actual > expected["$gt"]:
                    return False
                if "$lt" in expected and not actual < expected["$lt"]:
                    return False
            elif actual != expected:
                return False
        return True

    async def find_one(self, query):
        return next((doc for doc in self.documents if self._matches(doc, query)), None)

    async def update_one(self, query, update, upsert=False):
        document = await self.find_one(query)
        if document is None and upsert:
            document = {key: value for key, value in query.items() if not isinstance(value, dict)}
            self.documents.append(document)
        if document is None:
            return SimpleNamespace(modified_count=0)
        for key, value in update.get("$setOnInsert", {}).items():
            document.setdefault(key, value)
        document.update(update.get("$set", {}))
        for key, value in update.get("$inc", {}).items():
            document[key] = document.get(key, 0) + value
        return SimpleNamespace(modified_count=1)

    async def delete_one(self, query):
        for index, document in enumerate(self.documents):
            if self._matches(document, query):
                del self.documents[index]
                return SimpleNamespace(deleted_count=1)
        return SimpleNamespace(deleted_count=0)

    async def insert_one(self, document):
        self.documents.append(document.copy())
        return SimpleNamespace(inserted_id=len(self.documents))


class FakeDatabase:
    def __init__(self):
        self.collections = {}

    def __getitem__(self, name):
        return self.collections.setdefault(name, FakeCollection())


class EmailAuthenticationTests(unittest.IsolatedAsyncioTestCase):
    def test_smtp_use_tls_enables_starttls(self):
        smtp_context = MagicMock()
        smtp_client = smtp_context.__enter__.return_value

        with (
            patch.object(auth.settings, "SMTP_HOST", "smtp.example.org"),
            patch.object(auth.settings, "SMTP_PORT", 587),
            patch.object(auth.settings, "SMTP_FROM_EMAIL", "research@example.org"),
            patch.object(auth.settings, "SMTP_USERNAME", ""),
            patch.object(auth.settings, "SMTP_USE_SSL", False),
            patch.object(auth.settings, "SMTP_USE_STARTTLS", False),
            patch.object(auth.settings, "SMTP_USE_TLS", True),
            patch.object(auth.smtplib, "SMTP", return_value=smtp_context),
        ):
            auth._send_code_email("alice@gmail.com", "123456")

        smtp_client.starttls.assert_called_once()
        smtp_client.send_message.assert_called_once()

    async def test_sign_in_rejects_an_unregistered_account(self):
        database = FakeDatabase()

        with (
            patch.object(auth, "get_database", return_value=database),
            patch.object(auth, "_ensure_indexes", new=AsyncMock()),
            patch.object(auth.settings, "AUTH_SECRET_KEY", "test-only-secret-that-is-long-enough"),
        ):
            with self.assertRaises(HTTPException) as missing_account:
                await auth.sign_in(
                    EmailPasswordRequest(
                        email="newuser@gmail.com",
                        password="incorrect-password",
                    )
                )

        self.assertEqual(missing_account.exception.status_code, 401)
        self.assertEqual(database["users"].documents, [])

    async def test_signup_verifies_email_and_signin_uses_password(self):
        database = FakeDatabase()
        delivered = {}

        def capture_code(email, code):
            delivered.update(email=email, code=code)

        with (
            patch.object(auth, "get_database", return_value=database),
            patch.object(auth, "_ensure_indexes", new=AsyncMock()),
            patch.object(auth, "_send_code_email", side_effect=capture_code),
            patch.object(auth.settings, "AUTH_SECRET_KEY", "test-only-secret-that-is-long-enough"),
            patch.object(auth.settings, "AUTH_SESSION_DAYS", 7),
            patch.object(auth.settings, "SMTP_HOST", "smtp.example.org"),
            patch.object(auth.settings, "SMTP_FROM_EMAIL", "research@example.org"),
            patch.object(auth.settings, "SMTP_USERNAME", ""),
            patch.object(auth.settings, "SMTP_PASSWORD", ""),
        ):
            with self.assertRaises(HTTPException) as invalid_domain:
                await auth.request_signup_code(
                    SignupCodeRequest(
                        email="alice@example.org",
                        password="correct-password",
                        confirm_password="correct-password",
                    )
                )
            self.assertEqual(invalid_domain.exception.status_code, 422)

            with self.assertRaises(HTTPException) as mismatched_passwords:
                await auth.request_signup_code(
                    SignupCodeRequest(
                        email="alice@gmail.com",
                        password="correct-password",
                        confirm_password="another-password",
                    )
                )
            self.assertEqual(mismatched_passwords.exception.status_code, 422)

            response = await auth.request_signup_code(
                SignupCodeRequest(
                    email="  Alice@Gmail.com ",
                    password="correct-password",
                    confirm_password="correct-password",
                )
            )
            self.assertIn("verification code has been sent", response["message"])
            self.assertEqual(delivered["email"], "alice@gmail.com")
            challenge = database["email_login_challenges"].documents[0]
            self.assertNotIn("code", challenge)
            self.assertNotIn("password", challenge)
            self.assertNotEqual(
                challenge["password_credentials"]["password_hash"],
                "correct-password",
            )

            with self.assertRaises(HTTPException) as invalid_code:
                await auth.verify_email_code(
                    EmailCodeVerification(
                        email="alice@gmail.com",
                        code="000000" if delivered["code"] != "000000" else "000001",
                    )
                )
            self.assertEqual(invalid_code.exception.status_code, 400)

            session = await auth.verify_email_code(
                EmailCodeVerification(
                    email="ALICE@gmail.com",
                    code=delivered["code"],
                )
            )
            self.assertEqual(session["user"]["email"], "alice@gmail.com")
            self.assertEqual(
                database["auth_sessions"].documents[0]["token_hash"],
                hashlib.sha256(session["access_token"].encode()).hexdigest(),
            )
            user = await auth.require_current_user(f"Bearer {session['access_token']}")
            self.assertEqual(user["email"], "alice@gmail.com")

            with self.assertRaises(HTTPException) as second_use:
                await auth.verify_email_code(
                    EmailCodeVerification(
                        email="alice@gmail.com",
                        code=delivered["code"],
                    )
                )
            self.assertEqual(second_use.exception.status_code, 400)

            with self.assertRaises(HTTPException) as duplicate_signup:
                await auth.request_signup_code(
                    SignupCodeRequest(
                        email="alice@gmail.com",
                        password="another-password",
                        confirm_password="another-password",
                    )
                )
            self.assertEqual(duplicate_signup.exception.status_code, 409)

            with self.assertRaises(HTTPException) as wrong_password:
                await auth.sign_in(
                    EmailPasswordRequest(email="alice@gmail.com", password="wrong-password")
                )
            self.assertEqual(wrong_password.exception.status_code, 401)

            signed_in = await auth.sign_in(
                EmailPasswordRequest(
                    email="alice@gmail.com",
                    password="correct-password",
                )
            )
            self.assertEqual(signed_in["user"]["email"], "alice@gmail.com")
            self.assertEqual(len(database["users"].documents), 1)

            await auth.logout_current_user(f"Bearer {session['access_token']}")
            with self.assertRaises(HTTPException) as logged_out:
                await auth.require_current_user(f"Bearer {session['access_token']}")
            self.assertEqual(logged_out.exception.status_code, 401)
            await auth.logout_current_user(f"Bearer {signed_in['access_token']}")


if __name__ == "__main__":
    unittest.main()
