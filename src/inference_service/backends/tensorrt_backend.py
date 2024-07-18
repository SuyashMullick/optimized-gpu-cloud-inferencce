import tensorrt as trt
import torch
import numpy as np
import time
from typing import Dict, Any, List
from .base import InferenceBackend
from ..preprocessing import preprocess_image
from ..postprocessing import postprocess

class TensorRTBackend(InferenceBackend):
    def __init__(self, model_path: str, device: str = "cuda"):
        if device != "cuda":
            raise ValueError("TensorRT backend requires device='cuda'")
        super().__init__(model_path, device)
        self.engine = None
        self.context = None
        self.inputs = [] # List of {'name', 'shape', 'dtype', 'tensor'}
        self.outputs = []
        self.bindings = [] # List of pointers
        self.stream = None

    def load(self) -> None:
        print(f"Loading TensorRT engine from {self.model_path}...")
        logger = trt.Logger(trt.Logger.WARNING)
        with open(self.model_path, "rb") as f:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
            
        if not self.engine:
            raise RuntimeError("Failed to deserialize TensorRT engine")
            
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        # Allocate buffers
        self.bindings = [0] * self.engine.num_bindings
        
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = self.engine.get_binding_shape(i)
            # Convert -1 to 1 for explicit batch size 1
            curr_shape = list(shape)
            if curr_shape[0] == -1:
                curr_shape[0] = 1
            
            # Get dtype
            trt_dtype = self.engine.get_binding_dtype(i)
            # Map TRT dtype to Torch dtype
            if trt_dtype == trt.float32:
                dtype = torch.float32
            elif trt_dtype == trt.float16:
                dtype = torch.float16
            elif trt_dtype == trt.int32:
                dtype = torch.int32
            else:
                dtype = torch.float32 # fallback

            tensor = torch.zeros(tuple(curr_shape), dtype=dtype, device='cuda')
            
            binding_idx = self.engine.get_binding_index(name)
            self.bindings[binding_idx] = int(tensor.data_ptr())
            
            info = {
                "name": name,
                "shape": tuple(curr_shape),
                "tensor": tensor,
                "index": binding_idx
            }
            
            if self.engine.binding_is_input(i):
                self.inputs.append(info)
            else:
                self.outputs.append(info)
        
        self.initialized = True

    def warmup(self) -> None:
        if not self.initialized:
            self.load()
        print("Warming up TensorRT model...")
        # Execute once
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()

    def infer(self, image: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Run inference using TensorRT.
        """
        if not self.initialized:
            self.load()
        
        conf_thres = kwargs.get("conf", 0.25)
        imgsz = kwargs.get("imgsz", 640)

        # 1. Preprocess
        t0 = time.perf_counter()
        image_np, ratio, dwdh = preprocess_image(image, imgsz=imgsz)
        
        # Copy to input tensor
        # Assuming single input
        input_info = self.inputs[0]
        
        # image_np is (1, 3, H, W) float32
        # If engine expects FP16, cast
        if input_info['tensor'].dtype == torch.float16:
            input_tensor_host = torch.from_numpy(image_np).half()
        else:
            input_tensor_host = torch.from_numpy(image_np)
            
        input_info['tensor'].copy_(input_tensor_host)
        t1 = time.perf_counter()
        
        # 2. Inference
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()
        t2 = time.perf_counter()
        
        # 3. Postprocess
        # Fetch output
        # YOLOv8 output: (1, 84, 8400)
        output_info = self.outputs[0]
        output_tensor = output_info['tensor'] # on GPU
        
        # We can move to CPU for postprocessing (NMS)
        prediction = output_tensor.cpu().numpy()
        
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
