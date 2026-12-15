#!/bin/bash
# Serve a ~70B judge with vLLM and label trajectory pairs with query_llm.py, in one job.
# Weights come from Unity's shared mirror under /datasets/ai (no download, no HF token).
#
# One-time setup on Unity (login node):
#   git clone https://github.com/Stephanehk/Learning-OA-From-Prefs && cd Learning-OA-From-Prefs
#   python3 -m venv venv && source venv/bin/activate
#   pip install numpy scipy matplotlib vllm             # vllm brings its own CUDA torch
#   git clone https://github.com/a-bhavana04/llm-preferences
#   cp llm-preferences/query_llm.py llm-preferences/h1_preference_model/*.py llm-preferences/run_judge_unity.sbatch .
#   mkdir -p data/llm_labels data/human_prefs logs
#   unzip -j human_prefs.zip 'human_prefs/*' -x '__MACOSX/*' -d data/human_prefs   # zip copied over with scp
#   python load_human_prefs.py        # must print "1793 labels"
#
# Submit from the Learning-OA-From-Prefs root:
#   sbatch run_judge_unity.sbatch                                         # Qwen2.5-72B, 60 discriminating pairs
#   VARIANT=regret_given sbatch run_judge_unity.sbatch                    # capability check
#   JUDGE=llama QUANT=fp8 TP=2 NAME=llama3.1-70b-fp8 VARIANT="rewards regret_given" GPU_UTIL=0.94 \
#     sbatch --job-name=judge-llama70b-fp8 --gpus=2 --constraint="vram80|l40s" --cpus-per-task=8 --mem=120G run_judge_unity.sbatch
#   QUANT=fp8 TP=2 NAME=qwen2.5-72b-fp8 sbatch --gpus=2 --constraint="vram80|l40s" --cpus-per-task=8 --mem=120G run_judge_unity.sbatch  # faster to schedule
#   JUDGE=qwen32 QUANT=fp8 TP=1 NAME=qwen2.5-32b-fp8 sbatch --gpus=1 --cpus-per-task=8 --mem=64G run_judge_unity.sbatch   # 32B scale point
#   JUDGE=gemma27 QUANT=fp8 TP=1 NAME=gemma-3-27b-fp8 VARIANT="rewards regret_given" sbatch --gpus=1 --cpus-per-task=8 --mem=64G run_judge_unity.sbatch
#   JUDGE=mistral24 QUANT=fp8 TP=1 NAME=mistral-small-24b-fp8 VARIANT="rewards regret_given" sbatch --gpus=1 --cpus-per-task=8 --mem=64G run_judge_unity.sbatch
#   PAIRS=separating N_PAIRS=0 VARIANT=vstar sbatch --time=12:00:00 run_judge_unity.sbatch
#
#SBATCH --job-name=judge-70b
#SBATCH --partition=gpu-preempt-highvram,gpu-highvram   # A100-80GB / H100 nodes live here
#SBATCH --nodes=1                      # Unity requires --nodes for multi-GPU jobs; TP needs one node
#SBATCH --gpus=4                       # 72B bf16 ~136 GiB weights -> 4 GPUs, tensor parallel
#SBATCH --constraint=vram48&bf16       # >=48GB and bf16-capable (excludes Quadro RTX 8000, which hung)
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source venv/bin/activate

JUDGE=${JUDGE:-qwen}
VLLM_EXTRA=${VLLM_EXTRA:-}                # extra flags passed to vllm serve
case "$JUDGE" in
  qwen)  MODEL=${MODEL:-/datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-72B-Instruct/snapshots/495f39366efef23836d0cfae4fbe635880d2be31}
         NAME=${NAME:-qwen2.5-72b} ;;
  qwen32) MODEL=${MODEL:-/datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-32B-Instruct/snapshots/5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd}
         NAME=${NAME:-qwen2.5-32b} ;;
  gemma27) MODEL=${MODEL:-/datasets/ai/gemma/hub/models--google--gemma-3-27b-it/snapshots/005ad3404e59d6023443cb575daa05336842228a}
         NAME=${NAME:-gemma-3-27b}
         VLLM_EXTRA="${VLLM_EXTRA:-} --attention-backend TRITON_ATTN" ;;   # default FlashInfer JIT needs nvcc (absent on nodes)
  mistral24) MODEL=${MODEL:-/datasets/ai/mixtral/hub/models--mistralai--Mistral-Small-3.2-24B-Instruct-2506/snapshots/cb17b97769b0305ddc717ede4a4ef6fd54ef8371}
         NAME=${NAME:-mistral-small-3.2-24b}
         VLLM_EXTRA="${VLLM_EXTRA:-} --tokenizer-mode mistral" ;;   # snapshot ships only tekken.json
                 # NOTE: failed on Unity (job 3052660): multimodal model, snapshot lacks preprocessor_config.json
  llama) MODEL=${MODEL:-/datasets/ai/llama3/hub/models--meta-llama--Meta-Llama-3.1-70B-Instruct/snapshots/33101ce6ccc08fa6249c10a543ebfcac65173393}
         NAME=${NAME:-llama3.1-70b} ;;
  *) echo "JUDGE must be qwen, qwen32, gemma27, mistral24 or llama"; exit 1 ;;
esac
PAIRS=${PAIRS:-discriminating}
N_PAIRS=${N_PAIRS:-60}
VARIANT=${VARIANT:-rewards}           # one prompt variant, or several separated by spaces (run in turn)
MAX_LEN=${MAX_LEN:-4096}              # longest prompt is ~900 tokens + up to 2000 reply tokens
GPU_UTIL=${GPU_UTIL:-0.90}
TP=${TP:-4}
QUANT=${QUANT:-}                      # e.g. fp8: on-the-fly 8-bit weights, 72B fits on 2 x 80 GB
PORT=${PORT:-$((8000 + SLURM_JOB_ID % 1000))}
export HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME:-${SLURM_SUBMIT_DIR}/hf_cache}
STARTUP_MIN=${STARTUP_MIN:-45}         # give up if vLLM is not serving by then
# Multi-GPU on PCIe nodes (L40S, RTX 8000): vLLM custom all-reduce / NCCL P2P hung for 4h at
# CUDA-graph capture (job 2977384) and NCCL init (job 2976922). Use plain NCCL without P2P.
TP_ARGS=""
if [ "$TP" -gt 1 ]; then TP_ARGS="--disable-custom-all-reduce"; export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}; fi

echo "judge=$NAME quant=${QUANT:-bf16} tp=$TP pairs=$PAIRS n=$N_PAIRS variant=$VARIANT on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"

# NAME is the served model name -> output file data/llm_labels/<NAME>_..., matching the 7B/14B runs
vllm serve "$MODEL" --served-model-name "$NAME" --tensor-parallel-size "$TP" ${QUANT:+--quantization $QUANT} $TP_ARGS $VLLM_EXTRA \
  --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" --port "$PORT" \
  > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM on :$PORT (up to ${STARTUP_MIN} min) ..."
START=$SECONDS
until curl -sf "http://localhost:${PORT}/v1/models" > /dev/null; do
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died; see logs/vllm-${SLURM_JOB_ID}.log"; exit 1; }
  [ $((SECONDS - START)) -lt $((STARTUP_MIN * 60)) ] || { echo "vLLM not up after ${STARTUP_MIN} min; giving up (see logs/vllm-${SLURM_JOB_ID}.log)"; exit 1; }
  sleep 30
done
echo "vLLM up at $(date)."

for V in $VARIANT; do
  echo "=== prompt variant $V at $(date)"
  python query_llm.py --base_url "http://localhost:${PORT}/v1" --api_key EMPTY \
    --model "$NAME" --pairs "$PAIRS" --n_pairs "$N_PAIRS" --prompt_variant "$V"
done
