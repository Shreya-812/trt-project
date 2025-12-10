import torch
import onnxruntime as ort
import numpy as np
import argparse

from models.model_einsum import EinsumModel
from models.model_decomposed import DecomposedModel


def load_onnx_output(path, sample_input):
    ort_sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ort_input = {ort_sess.get_inputs()[0].name: sample_input.cpu().numpy()}
    ort_out = ort_sess.run(None, ort_input)[0]
    return ort_out


def compare(a, b):
    diff = a - b
    return {
        "max_abs_error": diff.abs().max().item(),
        "mean_abs_error": diff.abs().mean().item(),
        "l2_error": torch.norm(diff).item()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["einsum", "decomposed"], default="einsum")
    parser.add_argument("--onnx", type=str, required=True)
    args = parser.parse_args()

    # choose model
    model = EinsumModel() if args.model == "einsum" else DecomposedModel()
    model.eval()

    # sample input (batch=1, channels=1, 28x28 image)
    x = torch.randn(1, 4, 16).float()


    # torch output
    torch_out = model(x).detach()

    # onnx output
    onnx_out = load_onnx_output(args.onnx, x)
    onnx_out = torch.tensor(onnx_out)

    # compare results
    result = compare(torch_out, onnx_out)

    print("\n--- Output Comparison ---")
    print("PyTorch Output Shape:", torch_out.shape)
    print("ONNX Output Shape:   ", onnx_out.shape)
    print("Max Abs Error:", result["max_abs_error"])
    print("Mean Abs Error:", result["mean_abs_error"])
    print("L2 Error:", result["l2_error"])
    print("-------------------------\n")


if __name__ == "__main__":
    main()
