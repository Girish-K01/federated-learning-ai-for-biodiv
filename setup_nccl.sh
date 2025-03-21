#!/bin/bash
export NCCL_DEBUG=INFO
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_TOPO_DUMP_FILE="/tmp/nccl_topo.xml"
export TF_XLA_FLAGS="--tf_xla_auto_jit=2"
export TF_FORCE_GPU_ALLOW_GROWTH="true"
echo "NCCL and TensorFlow environment variables set."
