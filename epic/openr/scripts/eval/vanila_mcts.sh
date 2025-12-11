#!/bin/bash

LM="Qwen2.5-Math-7B-Instruct"
RM="math-shepherd-mistral-7b-prm"
TASK="MATH"
SUBSET="math_train"
MAX_NEW_TOKENS=2048
TREE_MAX_DEPTH=50
NUM_WORKER=32
CONTROLLER_ADDR="http://0.0.0.0:28777"
SAVE_DIR="eval"

temps=(0.5)
num_seqs=(4)
seeds=(0 1 2 3 4)
width=4

for temp in "${temps[@]}"; do
  for seed in "${seeds[@]}"; do
    for num_seq in "${num_seqs[@]}"; do
      echo "Running vanila_mcts | seed=$seed | temp=$temp | num_seq=$num_seq | width=$width"
      python reason/evaluation/evaluate.py \
        --LM $LM \
        --RM $RM \
        --task_name $TASK \
        --subset $SUBSET \
        --seed $seed \
        --temperature $temp \
        --top_p 0.8 \
        --num_sequence $num_seq \
        --max_new_tokens $MAX_NEW_TOKENS \
        --tree_max_width $width \
        --tree_max_depth $TREE_MAX_DEPTH \
        --save_dir $SAVE_DIR \
        --method "vanila_mcts" \
        --num_worker $NUM_WORKER \
        --controller_addr $CONTROLLER_ADDR
    done
  done
done
