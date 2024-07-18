from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any, Optional

class InferenceBackend(ABC):
    """
    Abstract base class for all inference backends (PyTorch, ONNX, TensorRT).
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        self.initialized = False

    @abstractmethod
    def load(self) -> None:
        """
        Load the model and allocate resources.
        Should set self.initialized = True upon success.
        """
        pass

    @abstractmethod
    def warmup(self) -> None:
        """
        Run dummy inference to warm up the backend (caches, buffers, etc).
        """
        pass

    @abstractmethod
    def infer(self, image: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Execute inference on the input image.

        Args:
            image (np.ndarray): Input image, typically preprocessed.
                                Exact shape expectation depends on implementation 
                                (e.g., [1, 3, 640, 640]).
            **kwargs: Additional inference parameters (e.g. confidence threshold).

        Returns:
            Dict[str, Any]: Inference results (detections, etc).
        """
        pass
