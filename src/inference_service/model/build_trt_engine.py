import tensorrt as trt
import os
import sys
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.INFO)

def build_engine(onnx_file_path: str, engine_file_path: str, fp16: bool = True):
    """
    Builds a TensorRT engine from an ONNX file.
    """
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # Enable FP16 if supported and requested
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Parse ONNX
    if not os.path.exists(onnx_file_path):
        raise FileNotFoundError(f"ONNX file not found: {onnx_file_path}")
        
    with open(onnx_file_path, "rb") as model:
        if not parser.parse(model.read()):
            print("ERROR: Failed to parse the ONNX file.")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    # Handle inputs/outputs (assuming simple static shape for now 1x3x640x640)
    # If ONNX has dynamic shapes, we need optimization profiles.
    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    
    # Check if dynamic
    if inputs[0].shape[0] == -1:
        print("Dynamic shape detected, adding optimization profile...")
        profile = builder.create_optimization_profile()
        # Min, Opt, Max
        # Assuming input is 'images'
        profile.set_shape(inputs[0].name, (1, 3, 640, 640), (1, 3, 640, 640), (1, 3, 640, 640))
        config.add_optimization_profile(profile)

    print(f"Building engine for {onnx_file_path}...")
    # set_memory_pool_limit is for TRT 8.5+; for older valid too.
    # config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30) # 1GB
    
    # serialized_engine = builder.build_serialized_network(network, config) # TRT 8.6+
    # compatibility for older TRT
    try:
        engine_bytes = builder.build_serialized_network(network, config)
    except AttributeError:
        engine = builder.build_engine(network, config)
        engine_bytes = engine.serialize() if engine else None

    if engine_bytes:
        with open(engine_file_path, "wb") as f:
            f.write(engine_bytes)
        print(f"Engine saved to {engine_file_path}")
    else:
        print("Failed to build engine.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python build_trt_engine.py <onnx_path> <engine_path>")
    else:
        build_engine(sys.argv[1], sys.argv[2])
