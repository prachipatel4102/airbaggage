import math
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Literal
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "baggage_model.pkl"
INDEX_PATH = BASE_DIR / "frontend" / "index.html"

# Same threshold used in training (75th percentile of BagsPerHour)
HIGH_LOAD_THRESHOLD = 210.0

model = joblib.load(MODEL_PATH)

app = FastAPI(title="Baggage Recovery Risk API")


class ClaimInput(BaseModel):
    AirportCode: str
    AirlineCode: str
    IsInternational: Literal[0, 1] = 0
    IsConnecting: Literal[0, 1] = 0
    ConnectionTimeMinutes: Optional[float] = Field(None, ge=0)
    ArrivalDelayMinutes: Optional[float] = Field(None, ge=0)
    ScanGapMinutes: Optional[float] = Field(None, ge=0)
    LastScanStage: Literal["Origin", "Transfer", "Arrival", "Hold"]
    ClaimFiledHoursAfterArrival: float = Field(..., ge=0)
    WeatherSeverity: Literal["Clear", "Rain", "Fog", "Storm"]
    BagsPerHour: float = Field(..., ge=0)
    StaffOnShift: int = Field(..., ge=0)
    BagWeightKg: float = Field(..., ge=0)
    PassengerClass: Literal["Economy", "Premium", "Business"]
    ClaimType: Literal["Delayed", "Damaged", "Missing"]


def to_float_or_nan(v):
    return np.nan if v is None else float(v)


def build_features(c: ClaimInput) -> pd.DataFrame:
    delay = to_float_or_nan(c.ArrivalDelayMinutes)
    if not math.isnan(delay):
        delay = max(delay, 0)

    conn_time = to_float_or_nan(c.ConnectionTimeMinutes)
    connection_risk = int(
        c.IsConnecting == 1 and not math.isnan(conn_time) and conn_time < 55
    )

    if math.isnan(delay):
        delay_band = "nan"  # same string training produced for missing delay
    elif delay <= 15:
        delay_band = "low"
    elif delay <= 60:
        delay_band = "medium"
    else:
        delay_band = "high"

    row = {
        "ArrivalDelayMinutes": delay,
        "ClaimFiledHoursAfterArrival": max(c.ClaimFiledHoursAfterArrival, 0),
        "ScanGapMinutes": to_float_or_nan(c.ScanGapMinutes),
        "ConnectionRisk": connection_risk,
        "HighLoad": int(c.BagsPerHour > HIGH_LOAD_THRESHOLD),
        "StaffOnShift": c.StaffOnShift,
        "BagWeightKg": c.BagWeightKg,
        "AirportCode": c.AirportCode,
        "AirlineCode": c.AirlineCode,
        "IsInternational": str(c.IsInternational),
        "LastScanStage": c.LastScanStage,
        "WeatherSeverity": c.WeatherSeverity,
        "DelayBand": delay_band,
        "PassengerClass": c.PassengerClass,
        "ClaimType": c.ClaimType,
    }
    return pd.DataFrame([row])


def risk_level(p: float) -> str:
    if p >= 0.6:
        return "High"
    if p >= 0.4:
        return "Medium"
    return "Low"


@app.get("/")
def home():
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(claim: ClaimInput):
    X = build_features(claim)
    p = float(model.predict_proba(X)[0, 1])
    return {
        "non_recovery_probability": round(p, 4),
        "risk_level": risk_level(p),
        "recommend_priority_investigation": p >= 0.5,
    }