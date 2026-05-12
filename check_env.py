import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import torch

print("--- [Lung Disease Classifier Env Check] ---")
print(f"Keras version: {keras.__version__}")
print(f"Keras Backend: {keras.backend.backend()}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
else:
    print("GPU Device: [NOT FOUND]")
print("------------------------------------------")
