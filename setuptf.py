import os
import tensorflow as tf
from tensorflow.keras.mixed_precision import set_global_policy


set_global_policy('mixed_float16')

# Set NCCL environment variables
os.environ["NCCL_DEBUG"] = "INFO"
os.environ["NCCL_P2P_DISABLE"] = "0"
os.environ["NCCL_IB_DISABLE"] = "0"
os.environ["NCCL_SOCKET_IFNAME"] = "eth0"
os.environ["NCCL_TOPO_DUMP_FILE"] = "/tmp/nccl_topo.xml"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=2"

# Enable XLA (JIT compilation for TensorFlow optimizations)
tf.config.optimizer.set_jit(True)  

# Configure GPU memory growth
gpus = tf.config.experimental.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("GPU and NCCL configurations applied successfully.")
