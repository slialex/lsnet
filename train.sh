#!/usr/bin/env bash
set -e

export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
export WANDB_MODE=online
export NCCL_P2P_DISABLE=1

torchrun --nproc_per_node=2 --master_port=12345 main.py --model lsnet_t --data-path /home/lisiyu/Projects/LSnet/dataset/imagenet/ILSVRC/Data/CLS-LOC --dist-eval
