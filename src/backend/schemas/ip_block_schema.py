

from pydantic import BaseModel, IPvAnyAddress, Field


class IPBlockRequest(BaseModel):
    ip_address: IPvAnyAddress

    reason: str = Field(
        min_length=5,
        max_length=500
    )

    risk_level: str = Field(
        pattern="^(Low|Medium|High|Critical)$"
    )

    duration_minutes: int = Field(
        default=30,
        gt=0,
        le=1440
    )

