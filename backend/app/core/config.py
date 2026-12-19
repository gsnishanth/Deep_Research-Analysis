from pathlib import Path
from pydantic_settings import BaseSettings # allows Pydantic to read configuration values from environment variables, especially from a .env file. #
#if we use this base setting we dont need to hard cord the important key like everytime we dont need to call the url of mongo db and othere skey

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    PROJECT_NAME: str = "Deep Research Analysis API"
    MONGODB_URI: str = "mongodb://localhost:27017"
    GOOGLE_API_KEY: str = ""
    TAVILY_API_KEY: str = ""
    SEMANTIC_SCHOLAR_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash"
    AUTH_SECRET_KEY: str = ""
    AUTH_SESSION_DAYS: int = 7
    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    SMTP_FROM_EMAIL: str = ""
    SMTP_USE_SSL: bool = False
    SMTP_USE_STARTTLS: bool = True
    SMTP_USE_TLS: bool | None = None

    class Config:
        env_file = BACKEND_DIR / ".env"
        env_file_encoding = "utf-8"

settings = Settings()
