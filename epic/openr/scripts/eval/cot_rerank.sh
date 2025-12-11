#!/bin/bash

LM="Qwen2.5-Math-7B-Instruct"
RM="math-shepherd-mistral-7b-prm"
TASK="MATH"
SUBSET="math_test500"
MAX_NEW_TOKENS=2048
TREE_MAX_DEPTH=50
NUM_WORKER=32
CONTROLLER_ADDR="http://0.0.0.0:28777"
SAVE_DIR="eval"

methods=("best_of_n")
seeds=(0)
temps=(0.4 0.7 1.0)

for seed in "${seeds[@]}"; do
  for temp in "${temps[@]}"; do
    for method in "${methods[@]}"; do
        echo "Running $method | seed=$seed | temp=$temp | num_seq=16"
        python reason/evaluation/evaluate.py \
        --LM $LM \
        --RM $RM \
        --task_name $TASK \
        --subset $SUBSET \
        --seed $seed \
        --temperature $temp \
        --top_p 0.8 \
        --num_sequence 16 \
        --max_new_tokens $MAX_NEW_TOKENS \
        --save_dir $SAVE_DIR \
        --method $method \
        --num_worker $NUM_WORKER \
        --controller_addr $CONTROLLER_ADDR
    done
  done
done
