#!/usr/bin/env bash
set -e

# Training
python run.py train 0 1 2 3 4 5 6 7 8 9 --backbone qwen3vl --benchmark trigap --gpus 0,1,2,3

# Average Final Performance (AFP) - last
python run.py infer 0 1 2 3 4 5 6 7 8 9 --backbone qwen3vl --benchmark trigap --gpus 0,1,2,3

# [Optional] Average Immediate Performance (AIP) - diagonal
# for task in {0..9}; do
#     python run.py infer "$task" --backbone qwen3vl --benchmark trigap --gpus 0,1,2,3
# done
