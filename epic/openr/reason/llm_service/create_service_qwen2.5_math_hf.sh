set -e
export PYTHONPATH=$(pwd)
 
HOST_ADDR=0.0.0.0
CONTROLER_PORT=28777
WORKER_BASE_PORT=30010

echo PYTHON_EXECUTABLE=$(which python3)
PYTHON_EXECUTABLE=$(which python3)

CUDA_DEVICE_BASE=0
POLICY_MODEL_NAME=Qwen/Qwen2.5-Math-7B-Instruct
VALUE_MODEL_NAME=peiyi9979/math-shepherd-mistral-7b-prm
MODEL_PATH=$POLICY_MODEL_NAME
VALUE_MODEL_PATH=$VALUE_MODEL_NAME

LOGDIR=logs_fastchat

# Start controller session
tmux start-server
tmux new-session -s epic -n controller -d
tmux send-keys -t epic:controller "export LOGDIR=${LOGDIR}" Enter
tmux send-keys -t epic:controller "$PYTHON_EXECUTABLE -m fastchat.serve.controller --port ${CONTROLER_PORT} --host $HOST_ADDR" Enter

NUM_LM_WORKER=4
NUM_RM_WORKER=4

echo "Wait 5 seconds ..."
sleep 5

echo "Starting policy workers"
for i in $(seq 0 $((NUM_LM_WORKER-1))); do
  WORKER_PORT=$((WORKER_BASE_PORT+i))
  tmux new-window -t epic -n policy_worker_$i
  tmux send-keys -t epic:policy_worker_$i "export LOGDIR=${LOGDIR}" Enter
  tmux send-keys -t epic:policy_worker_$i "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$((i+CUDA_DEVICE_BASE)) $PYTHON_EXECUTABLE -m reason.llm_service.workers.vllm_worker --model-path $MODEL_PATH --controller-address http://$HOST_ADDR:$CONTROLER_PORT --host $HOST_ADDR --port $WORKER_PORT --worker-address http://$HOST_ADDR:$WORKER_PORT" Enter
done

echo "Starting value workers"
for i in $(seq 0 $((NUM_RM_WORKER-1))); do
  WORKER_PORT=$((i+WORKER_BASE_PORT+NUM_LM_WORKER))
  tmux new-window -t epic -n value_worker_$i
  tmux send-keys -t epic:value_worker_$i "export LOGDIR=${LOGDIR}" Enter
  tmux send-keys -t epic:value_worker_$i "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$((i+NUM_LM_WORKER+CUDA_DEVICE_BASE)) $PYTHON_EXECUTABLE -m reason.llm_service.workers.reward_model_worker --model-path $VALUE_MODEL_PATH --controller-address http://$HOST_ADDR:$CONTROLER_PORT --host $HOST_ADDR --port $WORKER_PORT --worker-address http://$HOST_ADDR:$WORKER_PORT" Enter
done
