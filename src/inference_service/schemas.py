from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class Timings(BaseModel):
    preprocess: float
    inference: float
    postprocess: float
    total: float

class Detection(BaseModel):
    box: List[float] # [x1, y1, x2, y2]
    score: float
    class_id: int = 0
    label: str

class InferenceResponse(BaseModel):
    backend: str
    device: str
    detections: List[Dict[str, Any]] # using Dict for flexibility or explicit Detection
    timings_ms: Timings

class HealthResponse(BaseModel):
    status: str
    available_backends: List[str]
    available_devices: List[str]
