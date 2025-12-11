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

methods=("best_of_n" "beam_search" "vanila_mcts")
seeds=(0 1 2 3 4)
temps=(0.5 0.7 0.9)

for seed in "${seeds[@]}"; do
  for temp in "${temps[@]}"; do
    for method in "${methods[@]}"; do

      if [ "$method" == "best_of_n" ]; then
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

      else
        for num_seq in 2 4; do
          for width in 4; do
            echo "Running $method | seed=$seed | temp=$temp | num_seq=$num_seq | width=$width"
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
              --method $method \
              --num_worker $NUM_WORKER \
              --controller_addr $CONTROLLER_ADDR
          done
        done
      fi

    done
  done
done
