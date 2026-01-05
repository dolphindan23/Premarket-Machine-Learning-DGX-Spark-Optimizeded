# Dockerfile.worker.tf
# TensorFlow worker for LSTM, GRU, BiLSTM models
# DO NOT pip install tensorflow - NGC image already has GPU-enabled TF

FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# CRITICAL: Pre-install NumPy 1.x before any other packages to prevent NumPy 2.x from being pulled
# NGC TF 25.02 is compiled against NumPy 1.x and will fail if NumPy 2.x is installed
RUN pip install --no-cache-dir "numpy<2" "ml-dtypes<0.5"

# Install TF worker dependencies (no tensorflow pin!)
COPY requirements/requirements.tf.txt /tmp/requirements.tf.txt
RUN pip install --no-cache-dir -r /tmp/requirements.tf.txt

# Sanity check - must have CUDA-enabled TF with GPU visible
RUN python - <<'PY'
import sys
print("python", sys.version)
import tensorflow as tf
print("tf", tf.__version__)
print("built_with_cuda", tf.test.is_built_with_cuda())
gpus = tf.config.list_physical_devices("GPU")
print("gpus", gpus)
if not tf.test.is_built_with_cuda():
    print("ERROR: TensorFlow is not built with CUDA!")
    sys.exit(1)
print("OK: TensorFlow GPU build confirmed")
PY

ENV WORKER_BACKEND=tf
ENV PYTHONUNBUFFERED=1

COPY . /workspace

CMD ["python", "-m", "batch_worker"]
