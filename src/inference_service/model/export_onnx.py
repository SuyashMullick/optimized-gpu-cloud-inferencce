from ultralytics import YOLO
import sys

def export_onnx(model_path: str = "yolov8n.pt"):
    """
    Export YOLOv8 model to ONNX format.
    """
    model = YOLO(model_path)
    # Export params:
    # format='onnx'
    # dynamic=True -> allows variable input size (batch, 3, h, w)
    # simplify=True -> simplifies the graph
    # opset=12 -> good compatibility
    path = model.export(
        format="onnx",
        dynamic=True,
        simplify=True,
        opset=12
    )
    print(f"Exported to {path}")
    return path

if __name__ == "__main__":
    path = "yolov8n.pt"
    if len(sys.argv) > 1:
        path = sys.argv[1]
    export_onnx(path)
