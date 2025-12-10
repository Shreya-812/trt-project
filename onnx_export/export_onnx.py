# export_onnx.py
import torch
import os
from models.model_einsum import EinsumModel
from models.model_decomposed import DecomposedModel

OUTPUT_DIR = "onnx_export"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def export_model(model, name):
    model.eval()

    # ---- UPDATED: match new model input shape ----
    dummy = torch.randn(1, 4, 16)


    onnx_path = os.path.join(OUTPUT_DIR, f"{name}.onnx")

    print(f"\n🔹 Exporting {onnx_path} ...")

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"},
        }
    )

    print(f"✅ Saved: {onnx_path}")

def main():
    print("\n==== EXPORTING ONNX MODELS ====")

    # Einsum model (expected to fail in TRT later)
    export_model(EinsumModel(), "einsum_model")

    # Decomposed model (TensorRT-compatible)
    export_model(DecomposedModel(), "decomposed_model")

    print("\n🎉 All ONNX models exported successfully!\n")

if __name__ == "__main__":
    main()
