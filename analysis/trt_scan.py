import tensorrt as trt
import argparse
import sys

def scan_trt_ops(onnx_path):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)

    # EXPLICIT_BATCH flag required for ONNX
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    print(f"\nParsing ONNX model: {onnx_path}")

    with open(onnx_path, "rb") as f:
        success = parser.parse(f.read())

    if not success:
        print("\n❌ Parsing failed. Here are the errors:\n")
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit(1)

    print("\n✔ Model parsed successfully!\n")

    # collect operators
    ops = []
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        ops.append(layer.type)

    ops = list(map(str, ops))
    unique_ops = sorted(set(ops))

    print("--- Operators found in ONNX ---")
    for op in unique_ops:
        print(" •", op)

    print("\nTotal layers:", len(ops))

    return unique_ops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, required=True)
    args = parser.parse_args()

    scan_trt_ops(args.onnx)


if __name__ == "__main__":
    main()
