import argparse
import tensorrt as trt
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def build_engine(onnx_path, engine_path, fp16=False):
    print(f"Using TensorRT version: {trt.__version__}")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()

    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    parser = trt.OnnxParser(network, TRT_LOGGER)
    print(f"🔍 Parsing ONNX: {onnx_path}")

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            print("❌ ONNX parsing failed:")
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return

    # -----------------------------
    # DETECT INPUT SHAPE
    # -----------------------------
    input_tensor = network.get_input(0)
    input_name = input_tensor.name
    input_shape = tuple(input_tensor.shape)

    print(f"Input Tensor: {input_name} | Shape {input_shape}")

    # Check if dynamic
    is_dynamic = any(dim < 0 for dim in input_shape)

    if is_dynamic:
        print("⚠️ Dynamic input detected → Creating optimization profile")
        profile = builder.create_optimization_profile()

        # Replace -1 dims with reasonable values
        min_shape = tuple(1 if d < 0 else d for d in input_shape)
        opt_shape = tuple(4 if d < 0 else d for d in input_shape)
        max_shape = tuple(8 if d < 0 else d for d in input_shape)

        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)

        print(f"Dynamic profile set: min={min_shape}, opt={opt_shape}, max={max_shape}")

    else:
        print("✔ Detected STATIC shape → No optimization profile required")

    print("🔨 Building engine...")

    engine_bytes = builder.build_serialized_network(network, config)

    if engine_bytes is None:
        print("❌ Engine build FAILED.")
        return

    with open(engine_path, "wb") as f:
        f.write(engine_bytes)

    print(f"🎉 Engine saved successfully → {engine_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    build_engine(args.onnx, args.engine, fp16=args.fp16)


if __name__ == "__main__":
    main()
