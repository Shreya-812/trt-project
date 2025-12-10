#!/usr/bin/env python3
"""
build_engine_int8.py
Create an INT8 TensorRT engine from ONNX using a calibrator.

This is a template: you must provide a calibration dataset or generator.
The calibrator below (FileListCalibrator) shows a pattern to feed images/tensors.

Usage example:
  python build_engine_int8.py --onnx ../engines/mymodel.onnx --engine ../engines/mymodel_int8.trt --calib-list ../data/calib_list.txt

Calibration file format example (each line is a path to an image/tensor):
  /path/to/sample1.png
  /path/to/sample2.png
  ...

Notes:
 - You must adapt `preprocess_for_calib()` to produce the exact tensor shape the model expects.
 - The calibrator implements IInt8EntropyCalibrator2 with get_batch returning raw bytes.
"""
import argparse
import os
import json
from pathlib import Path
import tensorrt as trt
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--calib-list", required=True, help="Text file: one sample path per line for calibration")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-workspace", type=int, default=1 << 30)
    return p.parse_args()

# ---- Calibrator skeleton ----
class FileListCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, sample_list, batch_size, input_shape, cache_file="calib.cache"):
        super().__init__()
        self.sample_list = sample_list
        self.batch_size = batch_size
        self.input_shape = input_shape  # e.g., (1, 3, 224, 224)
        self.cache_file = cache_file
        self.current_index = 0
        # reserve a host buffer for a batch
        self.batch_bytes = int(np.prod(self.input_shape) * np.dtype(np.float32).itemsize * self.batch_size)
        self.device_input = None  # we avoid pycuda here; TensorRT calibrator can return host pointer bytes
        print(f"Calibrator initialized: {len(sample_list)} samples, batch_size={batch_size}, shape={input_shape}")

    def preprocess_for_calib(self, path):
        # TODO: replace with your actual preprocessing (resize, normalize, to NCHW, float32)
        import cv2
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.resize(img, (self.input_shape[3], self.input_shape[2]))
        arr = img.transpose(2,0,1).astype(np.float32)  # HWC -> CHW
        arr = arr / 255.0
        return arr

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index >= len(self.sample_list):
            return None

        batch_data = []
        for b in range(self.batch_size):
            if self.current_index >= len(self.sample_list):
                # pad with zeros
                batch_data.append(np.zeros(self.input_shape[1:], dtype=np.float32))
            else:
                arr = self.preprocess_for_calib(self.sample_list[self.current_index])
                batch_data.append(arr)
            self.current_index += 1

        batch_np = np.stack(batch_data, axis=0).astype(np.float32)  # (B, C, H, W)
        # TensorRT expects a pointer to contiguous memory; return as raw bytes
        return [batch_np.tobytes()]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print("Using calibration cache:", self.cache_file)
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        print("Writing calibration cache:", self.cache_file)
        with open(self.cache_file, "wb") as f:
            f.write(cache)

# ---- INT8 engine build ----
def build_int8(onnx_path, engine_path, calib_list_path, batch_size=8, max_workspace=1<<30):
    logger = TRT_LOGGER
    builder = trt.Builder(logger)
    explicit_flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(explicit_flag)
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise SystemExit("Failed to parse ONNX model for INT8")

    config = builder.create_builder_config()
    config.max_workspace_size = max_workspace
    config.set_flag(trt.BuilderFlag.INT8)

    # Create calibrator
    with open(calib_list_path, "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    # Detect input shape from network's first input (assuming static shape for calibration)
    inp = network.get_input(0)
    shape = tuple(inp.shape)  # might be -1 for dynamic, adapt if needed
    # For safety, if there's a -1 in shape, you must replace with concrete shape expected for calibration
    if any([s < 0 for s in shape]):
        # replace -1 with 1 or a known dim (update as per your model)
        shape = tuple([1 if s < 0 else s for s in shape])
    calibrator = FileListCalibrator(lines, batch_size, shape)
    config.int8_calibrator = calibrator

    print("Building INT8 engine (this may be slow)...")
    # Try multiple build APIs
    engine = None
    try:
        if hasattr(builder, "build_engine"):
            engine = builder.build_engine(network, config)
        else:
            if hasattr(builder, "build_serialized_network"):
                serialized = builder.build_serialized_network(network, config)
                runtime = trt.Runtime(logger)
                engine = runtime.deserialize_cuda_engine(serialized)
            else:
                raise RuntimeError("No suitable build API found")
    except Exception as e:
        print("Engine build error:", e)
        raise

    if engine is None:
        raise RuntimeError("INT8 build returned None")

    with open(engine_path, "wb") as f:
        f.write(engine.serialize())
    print("INT8 engine saved to:", engine_path)

def main():
    args = parse_args()
    build_int8(args.onnx, args.engine, args.calib_list, batch_size=args.batch_size, max_workspace=args.max_workspace)

if __name__ == "__main__":
    main()
