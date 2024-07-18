import argparse
import time
import numpy as np
import cv2
import os
import torch
import json
from tabulate import tabulate
from typing import List, Dict

# Imports
from .backends.pytorch_backend import PyTorchBackend
from .backends.onnx_backend import ONNXBackend
from .backends.tensorrt_backend import TensorRTBackend
from .model.export_onnx import export_onnx
from .model.build_trt_engine import build_engine

# Constants
MODEL_PATH = "yolov8n.pt"
ONNX_PATH = "yolov8n.onnx"
ENGINE_PATH = "yolov8n.engine"
IMAGE_URL = "https://ultralytics.com/images/bus.jpg"
IMAGE_PATH = "bus.jpg"

def download_image():
    if not os.path.exists(IMAGE_PATH):
        print(f"Downloading {IMAGE_URL}...")
        os.system(f"curl -L {IMAGE_URL} -o {IMAGE_PATH}")
    return cv2.imread(IMAGE_PATH)

def setup_models():
    print("Setting up models...")
    # 1. PyTorch (auto-downloads)
    PyTorchBackend(MODEL_PATH).load() # ensures download
    
    # 2. Export ONNX
    if not os.path.exists(ONNX_PATH):
        print("Exporting ONNX...")
        export_onnx(MODEL_PATH)
        
    # 3. Build TRT (if cuda)
    if torch.cuda.is_available() and not os.path.exists(ENGINE_PATH):
        print("Building TensorRT Engine...")
        try:
            build_engine(ONNX_PATH, ENGINE_PATH)
        except Exception as e:
            print(f"Skipping TRT build: {e}")

def run_benchmark(backend_name, device, iterations=50, image=None):
    try:
        if backend_name == "pytorch":
            backend = PyTorchBackend(MODEL_PATH, device)
        elif backend_name == "onnx":
            if not os.path.exists(ONNX_PATH): return None
            backend = ONNXBackend(ONNX_PATH, device)
        elif backend_name == "tensorrt":
            if not os.path.exists(ENGINE_PATH): return None
            backend = TensorRTBackend(ENGINE_PATH, device)
        else:
            return None

        backend.load()
        backend.warmup()
        
        latencies = []
        for _ in range(iterations):
            start = time.perf_counter()
            backend.infer(image)
            latencies.append((time.perf_counter() - start) * 1000)
            
        return latencies
    except Exception as e:
        print(f"Failed {backend_name} on {device}: {e}")
        return None

def validate(image):
    print("\n--- Validation ---")
    results = {}
    
    # 1. PyTorch (Reference)
    try:
        pt_backend = PyTorchBackend(MODEL_PATH, "cpu")
        pt_backend.load()
        pt_res = pt_backend.infer(image)
        results['pytorch_cpu'] = pt_res['detections']
        print(f"PyTorch CPU: {len(pt_res['detections'])} detections")
    except Exception as e:
        print(f"PyTorch Validation Failed: {e}")
        return

    # 2. ONNX
    if os.path.exists(ONNX_PATH):
        try:
            onnx_backend = ONNXBackend(ONNX_PATH, "cpu")
            onnx_backend.load()
            onnx_res = onnx_backend.infer(image)
            results['onnx_cpu'] = onnx_res['detections']
            diff = len(onnx_res['detections']) - len(results['pytorch_cpu'])
            print(f"ONNX CPU: {len(onnx_res['detections'])} detections (Delta: {diff})")
        except Exception as e:
            print(f"ONNX Validation Failed: {e}")

    # 3. TensorRT
    if torch.cuda.is_available() and os.path.exists(ENGINE_PATH):
        try:
            trt_backend = TensorRTBackend(ENGINE_PATH, "cuda")
            trt_backend.load()
            trt_res = trt_backend.infer(image)
            results['tensorrt'] = trt_res['detections']
            diff = len(trt_res['detections']) - len(results['pytorch_cpu'])
            print(f"TensorRT: {len(trt_res['detections'])} detections (Delta: {diff})")
        except Exception as e:
            print(f"TensorRT Validation Failed: {e}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--setup", action="store_true")
    args = parser.parse_args()

    if args.setup:
        setup_models()

    img = download_image()
    if img is None:
        # Create dummy
        img = np.zeros((640, 640, 3), dtype=np.uint8)

    # Validate
    validate(img)

    # Benchmark
    print("\n--- Benchmarking ---")
    configs = [
        ("pytorch", "cpu"),
        ("pytorch", "cuda"),
        ("onnx", "cpu"),
        ("onnx", "cuda"),
        ("tensorrt", "cuda")
    ]
    
    summary = []
    
    for backend, device in configs:
        if device == "cuda" and not torch.cuda.is_available():
            continue
            
        print(f"Running {backend} on {device}...")
        lats = run_benchmark(backend, device, args.iterations, img)
        if lats:
            lats = np.array(lats)
            mean_lat = np.mean(lats)
            p50 = np.percentile(lats, 50)
            p95 = np.percentile(lats, 95)
            throughput = 1000.0 / mean_lat
            
            summary.append({
                "Backend": backend,
                "Device": device,
                "Mean Latency (ms)": f"{mean_lat:.2f}",
                "P50 (ms)": f"{p50:.2f}",
                "P95 (ms)": f"{p95:.2f}",
                "Throughput (img/s)": f"{throughput:.2f}"
            })

    print("\nResults:")
    print(tabulate(summary, headers="keys", tablefmt="github"))
    
    # Save JSON
    with open("benchmark_results.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
