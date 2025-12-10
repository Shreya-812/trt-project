import numpy as np

# Create a deterministic random example input
np.random.seed(0)
x = np.random.randn(1, 32, 32).astype(np.float32)

np.save("tests/sample_input.npy", x)
print("Saved tests/sample_input.npy with shape:", x.shape)
