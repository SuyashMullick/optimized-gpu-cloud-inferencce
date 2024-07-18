import numpy as np
import time
from typing import Dict, Any, Optional
import onnxruntime as ort
from .base import InferenceBackend
from ..preprocessing import preprocess_image
from ..postprocessing import postprocess

class ONNXBackend(InferenceBackend):
    def __init__(self, model_path: str, device: str = "cpu"):
        super().__init__(model_path, device)
        self.session = None
        self.input_name = None
        self.output_names = None

    def load(self) -> None:
        """Load ONNX model."""
        print(f"Loading ONNX model from {self.model_path} to {self.device}...")
        
        providers = []
        if self.device == "cuda":
            # Check availability
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers.append("CUDAExecutionProvider")
            else:
                print("Warning: CUDA requested but not available in ONNX Runtime. Fallback to CPU.")
                providers.append("CPUExecutionProvider")
        else:
            providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(self.model_path, providers=providers)
        
        # Get input/output metadata
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]
        
        self.initialized = True

    def warmup(self) -> None:
        if not self.initialized:
            self.load()
        
        # Dummy input
        # Assuming dynamic shape or 640x640 default
        dummy_input = np.zeros((1, 3, 640, 640), dtype=np.float32)
        print("Warming up ONNX model...")
        self.session.run(self.output_names, {self.input_name: dummy_input})

    def infer(self, image: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Run inference using ONNX Runtime.
        Measure separate timings.
        """
        if not self.initialized:
            self.load()
            
        conf_thres = kwargs.get("conf", 0.25)
        # iou_thres = kwargs.get("iou", 0.45) # Not currently piped to postprocess, using default
        imgsz = kwargs.get("imgsz", 640)

        # 1. Preprocess
        t0 = time.perf_counter()
        input_tensor, ratio, dwdh = preprocess_image(image, imgsz=imgsz)
        t1 = time.perf_counter()
        
        # 2. Inference
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        t2 = time.perf_counter()
        
        # Output is list of ndarrays. YOLOv8 typically has one output (1, 84, 8400)
        prediction = outputs[0]
        
        # 3. Postprocess
        detections = postprocess(prediction, ratio, dwdh, conf_thres=conf_thres)
        t3 = time.perf_counter()
        
        return {
            "detections": detections,
            "timings_ms": {
                "preprocess": (t1 - t0) * 1000,
                "inference": (t2 - t1) * 1000,
                "postprocess": (t3 - t2) * 1000,
                "total": (t3 - t0) * 1000
            }
        }
