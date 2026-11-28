from pydantic import BaseModel, Field, EmailStr


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    display_name: str = Field(min_length=1, max_length=120)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=10, ge=1, le=50)
    offset: int = Field(default=0, ge=0, le=10000)
    location: str | None = None
    work_mode: str | None = None
    employment_type: str | None = None
    experience: str | None = None
    skills: list[str] = Field(default_factory=list, max_length=20)
    fusion: str | None = None


class ProfileRequest(BaseModel):
    name: str = Field(default="Candidate", max_length=120)
    skills: list[str] = Field(default_factory=list, max_length=50)
    experience: str = Field(default="Fresher", max_length=80)
    location: str = Field(default="", max_length=160)
    work_mode: str = Field(default="Any", max_length=30)
    employment_type: str = Field(default="Any", max_length=60)
    desired_role: str = Field(default="", max_length=300)
    resume_text: str = Field(default="", max_length=12000)
    resume_retention_opt_in: bool = False


class SavedJobRequest(BaseModel):
    job_id: str = Field(min_length=1, max_length=128)
    saved: bool = True


class ExplainRequest(BaseModel):
    job_ids: list[str] = Field(min_length=1, max_length=5)
    question: str = Field(default="Why is this job suitable for me?", max_length=500)


class AssistantRequest(BaseModel):
    message: str | None = Field(default=None, min_length=1, max_length=2000)
    query: str | None = Field(default=None, min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=64)


class FeedbackRequest(BaseModel):
    job_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=500)
    relevance: int = Field(ge=0, le=2)
