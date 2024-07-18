import numpy as np
import cv2
from typing import Tuple, Optional

def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = False,
    scale_fill: bool = False,
    scale_up: bool = True,
    stride: int = 32
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """
    Resize image to a 32-pixel-multiple rectangle.
    Reference: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/ops.py
    """
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scale_up:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scale_fill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    
    return img, ratio, (dw, dh)

def preprocess_image(img: np.ndarray, imgsz: int = 640) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """
    Preprocess image for ONNX/TensorRT inference.
    Returns:
        blob (np.ndarray): (1, 3, H, W) float32, RGB, 0-1 normalized
        ratio (tuple): scaling ratio
        dwdh (tuple): padding
    """
    # 1. Letterbox
    image, ratio, dwdh = letterbox(img, new_shape=(imgsz, imgsz), auto=False)
    
    # 2. HWC to CHW, BGR to RGB
    image = image.transpose((2, 0, 1))  # HWC to CHW
    image = np.ascontiguousarray(image[::-1, ...])  # BGR to RGB
    
    # 3. Normalize
    image = image.astype(np.float32)
    image /= 255.0  # 0 - 255 to 0.0 - 1.0
    
    # 4. Batch dim
    image = np.expand_dims(image, axis=0)
    
    return image, ratio, dwdh
