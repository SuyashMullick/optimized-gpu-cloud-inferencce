import numpy as np
from typing import Dict, Any, List
from ultralytics import YOLO
import torch
from .base import InferenceBackend

class PyTorchBackend(InferenceBackend):
    def __init__(self, model_path: str, device: str = "cpu"):
        super().__init__(model_path, device)
        self.model = None

    def load(self) -> None:
        """Load YOLOv8 model using Ultralytics."""
        print(f"Loading PyTorch model from {self.model_path} to {self.device}...")
        self.model = YOLO(self.model_path)
        # Note: Ultralytics handles device moving during inference usually, 
        # but we can force it here if needed.
        # It's better to pass device='cuda' during inference call for Ultralytics 
        # to ensure it moves if not already.
        self.initialized = True

    def warmup(self) -> None:
        """Run a dummy inference."""
        if not self.initialized:
            self.load()
        
        # Create a dummy image
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        print("Warming up PyTorch model...")
        self.model(dummy_img, device=self.device, verbose=False)

    def infer(self, image: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Run inference using Ultralytics YOLO.
        
        Args:
            image: Raw input image (H, W, C) BGR (OpenCV format)
            **kwargs: Configs like conf_thres, iou_thres
        """
        if not self.initialized:
            self.load()

        # Parse kwargs for overrides
        conf = kwargs.get("conf", 0.25)
        # iou = kwargs.get("iou", 0.7) # Ultralytics uses 'iou' for NMS threshold
        # imgsz = kwargs.get("imgsz", 640)
        
        # Ultralytics call
        # We pass the image directly. It handles pre/post processing.
        results = self.model(
            image, 
            device=self.device, 
            conf=conf, 
            verbose=False
        )
        
        result = results[0]
        
        # Extract timings
        # result.speed is {'preprocess': float, 'inference': float, 'postprocess': float}
        timings = result.speed
        timings['total'] = sum(timings.values())
        
        # Extract detections
        # result.boxes is a Boxes object
        detections = []
        for box in result.boxes:
            # box.xyxy is (1, 4), box.conf is (1,), box.cls is (1,)
            b = box.xyxy[0].cpu().numpy().tolist()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            label = result.names[cls_id]
            
            detections.append({
                "box": b,
                "score": conf,
                "class": cls_id,
                "label": label
            })

        return {
            "detections": detections,
            "timings_ms": timings
        }
