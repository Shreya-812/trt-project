import tensorrt as trt
import torch
import numpy as np

ENGINE_PATH = "engines/einsum_model_engine.trt"


def load_engine(path):
    logger = trt.Logger(trt.Logger.WARNING)
    with open(path, "rb") as f:
        engine_bytes = f.read()
    runtime = trt.Runtime(logger)
    return runtime.deserialize_cuda_engine(engine_bytes)


def infer(engine, inp_np):
    ctx = engine.create_execution_context()

    # ----------------------------
    # 1. Identify I/O tensor names
    # ----------------------------
    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)

    print(f"Input tensor:  {input_name}")
    print(f"Output tensor: {output_name}")

    # ----------------------------
    # 2. Convert input to CUDA tensor
    # ----------------------------
    inp_torch = torch.from_numpy(inp_np).cuda()
    ctx.set_input_shape(input_name, inp_np.shape)

    # ----------------------------
    # 3. Allocate output torch tensor
    # ----------------------------
    out_shape = tuple(ctx.get_tensor_shape(output_name))
    out_torch = torch.empty(out_shape, dtype=torch.float32, device="cuda")

    # ----------------------------
    # 4. Bind tensor memory addresses
    # ----------------------------
    ctx.set_tensor_address(input_name, inp_torch.data_ptr())
    ctx.set_tensor_address(output_name, out_torch.data_ptr())

    # ----------------------------
    # 5. Run inference
    # ----------------------------
    ctx.execute_async_v3(stream_handle=torch.cuda.current_stream().cuda_stream)

    # Sync GPU
    torch.cuda.synchronize()

    return out_torch.cpu().numpy()


def main():
    print("Loading engine...")
    engine = load_engine(ENGINE_PATH)
    print("Engine loaded!\n")

    # Create dummy input
    x = torch.randn(1, 4, 16, dtype=torch.float32).numpy()

    # Run inference
    output = infer(engine, x)

    print("\nOutput:")
    print(output)


if __name__ == "__main__":
    main()
