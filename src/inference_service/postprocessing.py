import numpy as np
import cv2
from typing import List, Dict, Any

def xywh2xyxy(x):
    """
    Convert bounding box coordinates from (x_c, y_c, w, h) to (x1, y1, x2, y2).
    """
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y

def postprocess(
    prediction: np.ndarray, 
    ratio: float, 
    dwdh: tuple, 
    conf_thres: float = 0.25, 
    iou_thres: float = 0.45,
    nc: int = 80
) -> List[Dict[str, Any]]:
    """
    Postprocess YOLOv8 output.
    
    Args:
        prediction (np.ndarray): Shape (1, 84, 8400)
        ratio (tuple): (width_ratio, height_ratio)
        dwdh (tuple): (dw, dh) padding
        conf_thres (float): Confidence threshold
        iou_thres (float): NMS IOU threshold
        nc (int): Number of classes
        
    Returns:
        List[Dict]: List of detections [{'box': [x1, y1, x2, y2], 'score': float, 'class': int}, ...]
    """
    
    # 1. Transpose: (1, 84, 8400) -> (1, 8400, 84)
    # The output is (Batch, 4 box + nc classes, Anchors)
    prediction = np.transpose(prediction, (0, 2, 1))
    
    # Process batch 0 (since we support single image inference per requirement)
    pred = prediction[0] # (8400, 84)
    
    # 2. Filter by confidence
    # Boxes: cols 0-3 (xc, yc, w, h)
    # Classes: cols 4-84
    
    boxes = pred[:, :4]
    scores = pred[:, 4:]
    
    # Get max score and class index
    class_ids = np.argmax(scores, axis=1)
    max_scores = scores[np.arange(scores.shape[0]), class_ids]
    
    mask = max_scores > conf_thres
    
    boxes = boxes[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]
    
    if len(boxes) == 0:
        return []

    # 3. Convert xywh to xyxy
    boxes_xyxy = xywh2xyxy(boxes)
    
    # 4. NMS
    # cv2.dnn.NMSBoxes expects (x, y, w, h) for standard NMS, but we have xyxy?
    # Actually cv2.dnn.NMSBoxes takes xywh (top-left width height) or rotated.
    # Let's use cv2.dnn.NMSBoxes with our xywh converted to top-left-wh
    
    # boxes is currently center_x, center_y, w, h
    # Convert to top-left-x, top-left-y, w, h for cv2 NMS
    boxes_nms = np.copy(boxes)
    boxes_nms[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    boxes_nms[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    
    indices = cv2.dnn.NMSBoxes(
        bboxes=boxes_nms.tolist(),
        scores=max_scores.tolist(),
        score_threshold=conf_thres,
        nms_threshold=iou_thres
    )
    
    output = []
    
    if len(indices) > 0:
        indices = indices.flatten()
        
        # Select kept boxes
        keep_boxes = boxes_xyxy[indices]
        keep_scores = max_scores[indices]
        keep_classes = class_ids[indices]
        
        # 5. Scale coordinates back to original image
        # box coords were on resize+padded image
        # remove pad
        dw, dh = dwdh
        keep_boxes[:, 0] -= dw
        keep_boxes[:, 1] -= dh
        keep_boxes[:, 2] -= dw
        keep_boxes[:, 3] -= dh
        
        # scale
        # ratio is presumably (w_ratio, h_ratio)
        if isinstance(ratio, tuple):
            rx, ry = ratio
            keep_boxes[:, 0] /= rx
            keep_boxes[:, 1] /= ry
            keep_boxes[:, 2] /= rx
            keep_boxes[:, 3] /= ry
        else:
            keep_boxes /= ratio

        # Clip boxes to original dimensions? (Not strictly passed here, but good practice)
        # We'll skip clipping for now unless we pass original shape.
        
        for box, score, cls in zip(keep_boxes, keep_scores, keep_classes):
            output.append({
                "box": box.tolist(), # [x1, y1, x2, y2]
                "score": float(score),
                "class": int(cls),
                "label": f"{int(cls)}" # Can map to name later
            })
            
    return output
