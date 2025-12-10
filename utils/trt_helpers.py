import numpy as np
import tensorrt as trt
import os

logger = trt.Logger(trt.Logger.WARNING)


def load_engine(path: str):
    """
    Loads a serialized TensorRT engine (modern runtime).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Engine not found: {path}")

    runtime = trt.Runtime(logger)
    with open(path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    return engine


def save_engine(engine, path: str):
    """
    Saves a serialized engine to disk.
    """
    with open(path, "wb") as f:
        f.write(engine.serialize())


def list_tensors(engine):
    """
    Returns all tensor names (inputs + outputs).
    """
    names = []
    for i in range(engine.num_io_tensors):
        names.append(engine.get_tensor_name(i))
    return names


def set_shapes(ctx, engine, input_name, input_array):
    """
    For dynamic shapes – sets TRT tensor shape before enqueue.
    """
    if engine.is_shape_tensor(input_name):
        raise ValueError(f"{input_name} is a shape tensor, not network input.")

    ctx.set_input_shape(input_name, input_array.shape)


def infer_trt(engine, input_name, input_array):
    """
    Lightweight CPU-based I/O inference wrapper.
    (Using TRT's explicit memory buffers, no PyCUDA)
    """
    import torch  # used for cuda memory + stream

    ctx = engine.create_execution_context()

    # Set shapes for TRT 10.x dynamic tensors
    set_shapes(ctx, engine, input_name, input_array)

    # Allocate device memory using torch
    input_tensor = torch.as_tensor(input_array, device="cuda")
    output_name = engine.get_tensor_name(engine.num_io_tensors - 1)

    output_shape = ctx.get_tensor_shape(output_name)
    output_tensor = torch.empty(output_shape, dtype=torch.float32, device="cuda")

    # Bindings
    ctx.set_tensor_address(input_name, input_tensor.data_ptr())
    ctx.set_tensor_address(output_name, output_tensor.data_ptr())

    # Execute
    ctx.execute_async_v3(stream=torch.cuda.current_stream().cuda_stream)

    return output_tensor.cpu().numpy()
