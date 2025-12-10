import ctypes
import time
import numpy as np
import tensorrt as trt
import argparse
import os

# ------------------------------------------------------------
# Load cudart (CUDA runtime)
# ------------------------------------------------------------
CUDART_PATHS = [
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\cudart64_12.dll",
    "cudart64_12.dll",
]

cudart = None
for p in CUDART_PATHS:
    if os.path.exists(p):
        cudart = ctypes.CDLL(p)
        print(f"Loaded cudart: {p}")
        break

if cudart is None:
    raise FileNotFoundError("Could not load cudart64_12.dll")

# CUDA types
c_void_p = ctypes.c_void_p
c_size_t = ctypes.c_size_t

# ------------------------------------------------------------
# CUDA wrappers
# ------------------------------------------------------------
def cuda_malloc(nbytes):
    ptr = c_void_p()
    err = cudart.cudaMalloc(ctypes.byref(ptr), c_size_t(nbytes))
    if err != 0:
        raise RuntimeError(f"cudaMalloc failed with error code {err}")
    return ptr

def cuda_free(ptr):
    cudart.cudaFree(ptr)

def memcpy_htod(dst, src_np):
    err = cudart.cudaMemcpy(
        dst,
        src_np.ctypes.data_as(c_void_p),
        c_size_t(src_np.nbytes),
        1,        # cudaMemcpyHostToDevice
    )
    if err != 0:
        raise RuntimeError(f"cudaMemcpy HtoD failed with error {err}")

def memcpy_dtoh(dst_np, src):
    err = cudart.cudaMemcpy(
        dst_np.ctypes.data_as(c_void_p),
        src,
        c_size_t(dst_np.nbytes),
        2,        # cudaMemcpyDeviceToHost
    )
    if err != 0:
        raise RuntimeError(f"cudaMemcpy DtoH failed with error {err}")

# ------------------------------------------------------------
# Get engine bindings
# ------------------------------------------------------------
def get_bindings(engine):
    inputs = []
    outputs = []

    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            inputs.append(name)
        else:
            outputs.append(name)
    return inputs, outputs

# ------------------------------------------------------------
# Benchmark function
# ------------------------------------------------------------
def benchmark(engine, batch):
    ctx = engine.create_execution_context()

    # Engine input metadata
    input_name = engine.get_tensor_name(0)
    input_shape = (batch, 4, 16)   # FIXED shape for our model
    ctx.set_input_shape(input_name, input_shape)

    print(f"Using input shape: {input_shape}")

    # Allocate buffers
    input_np = np.random.randn(*input_shape).astype(np.float32)
    output_shape = (batch, 4, 8)
    output_np = np.zeros(output_shape, dtype=np.float32)

    input_dev = cuda_malloc(input_np.nbytes)
    output_dev = cuda_malloc(output_np.nbytes)

    # Transfer input → device
    memcpy_htod(input_dev, input_np)

    # Set tensor addresses
    ctx.set_tensor_address(input_name, int(input_dev.value))
    ctx.set_tensor_address("output", int(output_dev.value))

    # Warmup
    for _ in range(10):
        ctx.execute_async_v3(stream_handle=0)

    # Timed runs
    times = []
    for _ in range(50):
        t0 = time.time()
        ctx.execute_async_v3(stream_handle=0)
        cudart.cudaDeviceSynchronize()
        t1 = time.time()
        times.append((t1 - t0) * 1000)

    # Retrieve output
    memcpy_dtoh(output_np, output_dev)

    cuda_free(input_dev)
    cuda_free(output_dev)

    print(f"Avg latency: {np.mean(times):.3f} ms")
    print(f"Min latency: {np.min(times):.3f} ms")
    print(f"Max latency: {np.max(times):.3f} ms")
    print(f"Output sample: {output_np.flatten()[:8]}")


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":

    engine_path = "engines/decomposed_model_engine.trt"
    print("==========================================")
    print("        TensorRT Benchmarking")
    print("==========================================\n")

    print(f"Benchmarking Engine: {engine_path}")

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)

    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    print("Engine loaded.\n")

    benchmark(engine, batch=4)
