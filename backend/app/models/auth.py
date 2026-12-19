from pydantic import BaseModel, Field


class EmailPasswordRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class SignupCodeRequest(EmailPasswordRequest):
    confirm_password: str = Field(min_length=8, max_length=128)


class EmailCodeVerification(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    code: str = Field(pattern=r"^\d{6}$")
