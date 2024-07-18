import unittest
import numpy as np
import os
from inference_service.backends.pytorch_backend import PyTorchBackend

class TestBackends(unittest.TestCase):
    def setUp(self):
        # Use yolov8n.pt (will download if not exists)
        self.model_path = "yolov8n.pt"
        self.image = np.zeros((640, 640, 3), dtype=np.uint8)

    def test_pytorch_backend_cpu(self):
        backend = PyTorchBackend(self.model_path, device="cpu")
        backend.load()
        backend.warmup()
        
        result = backend.infer(self.image)
        
        self.assertIn("detections", result)
        self.assertIn("timings_ms", result)
        self.assertIsInstance(result["detections"], list)
        self.assertIsInstance(result["timings_ms"], dict)
        print(f"PyTorch CPU Timings: {result['timings_ms']}")

if __name__ == "__main__":
    unittest.main()
