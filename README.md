# Optimized Inference Service

A production-grade Python microservice for object detection (YOLOv8) designed for efficiency on both CPU and GPU.

## Features
- **Multi-Backend**: Switch between PyTorch, ONNX Runtime, and TensorRT at request time.
- **Unified API**: Consistent `POST /infer` interface regardless of the backend.
- **Optimization**:
  - **ONNX Runtime**: Hybrid execution on CPU/GPU.
  - **TensorRT**: Half-precision (FP16) inference on NVIDIA GPUs.
- **Deployment Ready**: Unified Dockerfile for local, Cloud Run, and GCE deployment.

## Architecture
The system uses a layered architecture:
1. **API Layer** (FastAPI): Handles request parsing and backend selection.
2. **Backend Interface** (`InferenceBackend`): Abstract base class ensuring consistency.
3. **Implementations**:
   - `PyTorchBackend`: Reference implementation using Ultralytics.
   - `ONNXBackend`: Low-latency execution via `onnxruntime`.
   - `TensorRTBackend`: High-throughput execution on GPU.
4. **Logic**: Shared `preprocessing` (Letterbox, Norm) and `postprocessing` (NMS).

## Backend Comparison

| Backend | Device | Pros | Cons |
|---------|--------|------|------|
| **PyTorch** | CPU/GPU | Easiest to use, reference accuracy. | High overhead, slower startup. |
| **ONNX** | CPU/GPU | Portable, faster than PyTorch on CPU. | Requires export step. |
| **TensorRT** | GPU | **Fastest** (FP16), low latency. | Build time, GPU specific. |

## Quick Start

### Local Setup
```bash
# Install dependencies
pip install .

# Run API
uvicorn src.inference_service.api:app --reload
```

### Run Benchmarks
This script downloads the model, exports it, builds the engine, and runs performance tests.
```bash
python -m src.inference_service.benchmark --setup
```

### Docker
```bash
docker build -t inference-service -f docker/Dockerfile .
docker run --gpus all -p 8000:8000 inference-service
```

## API Usage

**Inference**
```bash
curl -X POST -F "file=@image.jpg" \
     "http://localhost:8000/infer?backend=onnx&device=cpu"
```

**Response**
```json
{
  "backend": "onnx",
  "device": "cpu",
  "detections": [...],
  "timings_ms": {
    "preprocess": 2.1,
    "inference": 15.4,
    "postprocess": 1.2,
    "total": 18.7
  }
}
```

## Deployment
See `deploy/` directory for detailed instructions on:
- [Google Cloud Run](deploy/cloudrun.md)
- [Compute Engine GPU](deploy/gce_gpu.md)
