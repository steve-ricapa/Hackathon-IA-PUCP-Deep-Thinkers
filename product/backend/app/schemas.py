from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class Readiness(BaseModel):
    ready: bool
    model_available: bool
    engine_available: bool = False
    missing: list[str]
    engine: str = "ForeFire (no verificado)"
    warning: str


class SimulationRequest(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    duration_hours: int = Field(default=6, ge=1, le=24)
    ignition_time: datetime | None = None
    source: str = Field(default="ai_3km", pattern="^(gfs_27km|ai_3km|technical)$")
    model: str = Field(default="Rothermel", pattern="^(Rothermel|WindDriven)$")
    weather_mode: Literal['live', 'demo'] = 'live'
