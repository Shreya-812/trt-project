import numpy as np
import onnxruntime as ort
import torch
import sys
import os

# Allow importing models from parent folder
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.model_einsum import EinsumModel
from models.model_decomposed import DecomposedModel


def run_torch(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()


def run_onnx(onnx_path, x):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    out = sess.run(None, {input_name: x})[0]
    return out


def compare(a, b):
    diff = np.abs(a - b)
    return {
        "max_diff": float(diff.max()),
        "mean_diff": float(diff.mean()),
        "pass": diff.max() < 1e-3
    }


def main():
    print("\n=== VALIDATING MODEL OUTPUTS ===\n")

    # Load sample input
    x = np.load("tests/sample_input.npy")
    print("Loaded sample_input.npy, shape:", x.shape)

    # -----------------------------
    # Einsum model test
    # -----------------------------
    print("\n[1] Checking Einsum Model")
    torch_model = EinsumModel()

    torch_out = run_torch(torch_model, x)
    onnx_out = run_onnx("onnx_export/einsum_model.onnx", x)

    result = compare(torch_out, onnx_out)
    print("Einsum model comparison:", result)

    # -----------------------------
    # Decomposed model test
    # -----------------------------
    print("\n[2] Checking Decomposed Model")
    torch_model = DecomposedModel()

    torch_out = run_torch(torch_model, x)
    onnx_out = run_onnx("onnx_export/decomposed_model.onnx", x)

    result = compare(torch_out, onnx_out)
    print("Decomposed model comparison:", result)

    print("\n=== DONE ===\n")


if __name__ == "__main__":
    main()
