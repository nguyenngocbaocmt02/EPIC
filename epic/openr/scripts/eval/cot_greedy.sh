#!/bin/bash

LM="Qwen2.5-Math-7B-Instruct"
TASK="MATH"
SUBSET="math_train"
MAX_NEW_TOKENS=2048
NUM_WORKER=32
CONTROLLER_ADDR="http://0.0.0.0:28777"
SAVE_DIR="eval"

methods=("cot")
seeds=(0)
temps=(0.0)

for seed in "${seeds[@]}"; do
  for temp in "${temps[@]}"; do
    for method in "${methods[@]}"; do
        echo "Running $method | seed=$seed | temp=$temp | num_seq=1"
        python reason/evaluation/evaluate.py \
        --LM $LM \
        --task_name $TASK \
        --subset $SUBSET \
        --seed $seed \
        --temperature $temp \
        --max_new_tokens $MAX_NEW_TOKENS \
        --save_dir $SAVE_DIR \
        --method $method \
        --num_worker $NUM_WORKER \
        --controller_addr $CONTROLLER_ADDR
    done
  done
done
