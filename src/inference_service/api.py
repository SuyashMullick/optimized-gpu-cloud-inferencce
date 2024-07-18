from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Form
import uvicorn
import numpy as np
import cv2
import torch
import os
from contextlib import asynccontextmanager
from typing import Dict, Optional, Any

# Schemas
from .schemas import InferenceResponse, HealthResponse

# Backends
from .backends.pytorch_backend import PyTorchBackend
from .backends.onnx_backend import ONNXBackend
from .backends.tensorrt_backend import TensorRTBackend

# Global state
backends: Dict[str, Any] = {}
MODEL_PATH = os.getenv("MODEL_PATH", "yolov8n.pt")
ONNX_PATH = os.getenv("ONNX_PATH", "yolov8n.onnx")
ENGINE_PATH = os.getenv("ENGINE_PATH", "yolov8n.engine")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: could preload model here
    # For now, we load on demand to allow flexible config
    yield
    # Shutdown

app = FastAPI(title="Optimized Inference Service", lifespan=lifespan)

def get_backend(backend_name: str, device: str):
    key = f"{backend_name}_{device}"
    if key in backends:
        return backends[key]
    
    # Initialize
    if backend_name == "pytorch":
        backend = PyTorchBackend(model_path=MODEL_PATH, device=device)
    elif backend_name == "onnx":
        if not os.path.exists(ONNX_PATH):
            # Check if we can export? 
            # Ideally user runs export script.
            # We'll fail if missing.
            raise HTTPException(status_code=500, detail=f"ONNX model not found at {ONNX_PATH}")
        backend = ONNXBackend(model_path=ONNX_PATH, device=device)
    elif backend_name == "tensorrt":
        if not os.path.exists(ENGINE_PATH):
            raise HTTPException(status_code=500, detail=f"TRT Engine not found at {ENGINE_PATH}")
        if device != "cuda":
            raise HTTPException(status_code=400, detail="TensorRT requires device='cuda'")
        backend = TensorRTBackend(model_path=ENGINE_PATH, device=device)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown backend: {backend_name}")
    
    # Load and warmup
    try:
        backend.load()
        # backend.warmup() # Optional, might delay first request significantly
        backends[key] = backend
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load backend {backend_name}: {str(e)}")
        
    return backend

@app.post("/infer", response_model=InferenceResponse)
async def infer(
    file: UploadFile = File(...),
    backend: str = Query("pytorch", regex="^(pytorch|onnx|tensorrt)$"),
    device: str = Query("cpu", regex="^(cpu|cuda)$"),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    imgsz: int = Query(640, gt=0)
):
    # check gpu availability
    if device == "cuda" and not torch.cuda.is_available():
        raise HTTPException(status_code=400, detail="CUDA requested but not available")

    # Read image
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    model = get_backend(backend, device)
    
    try:
        result = model.infer(img, conf=conf, imgsz=imgsz)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    return {
        "backend": backend,
        "device": device,
        "detections": result["detections"],
        "timings_ms": result["timings_ms"]
    }

@app.get("/health", response_model=HealthResponse)
def health():
    available_devices = ["cpu"]
    if torch.cuda.is_available():
        available_devices.append("cuda")
    
    available_backends = ["pytorch"]
    # Check for files
    if os.path.exists(ONNX_PATH):
        available_backends.append("onnx")
    if os.path.exists(ENGINE_PATH):
        available_backends.append("tensorrt")
        
    return {
        "status": "healthy",
        "available_backends": available_backends,
        "available_devices": available_devices
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
