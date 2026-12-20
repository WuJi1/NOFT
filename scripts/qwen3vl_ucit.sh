#!/usr/bin/env bash
set -e

# Training
python run.py train 0 1 2 3 4 5 --backbone qwen3vl --benchmark ucit --gpus 0,1,2,3

# Average Final Performance - last
python run.py infer 0 1 2 3 4 5 --backbone qwen3vl --benchmark ucit --gpus 0,1,2,3

# [Optional] Average Immediate Performance - diagonal
# for task in {0..5}; do
#     python run.py infer "$task" --backbone qwen3vl --benchmark ucit --gpus 0,1,2,3
# done
