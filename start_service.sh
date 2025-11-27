#!/bin/bash

# Qwen3-VL-235B-A22B-Thinking Service Startup Script
# This script starts the vLLM server for the Qwen3-VL-235B-A22B-Thinking model

# Exit on any error
set -e

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting Qwen3-VL-235B-A22B-Thinking Service...${NC}"

# Set environment variables
export VLLM_USE_V1=0  # Use legacy engine for better memory efficiency with large models
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # Help with memory fragmentation during model loading

# Set CUDA environment variables
export CUDA_HOME=/usr/local/cuda-12.9
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Activate virtual environment
source /home/naresh/venvs/qwen3-vl-service/bin/activate

echo -e "${YELLOW}Virtual environment activated${NC}"

# Model configuration
MODEL_PATH="/home/naresh/models/qwen3-vl-235b-thinking"
PORT=7001
HOST="0.0.0.0"
DTYPE="bfloat16"
MAX_MODEL_LEN=32768  # Start conservative, can increase to  65536 or 131072
TENSOR_PARALLEL_SIZE=8  # Using all 8 H100 GPUs - REQUIRED for 236B model
GPU_MEMORY_UTIL=0.80  # Reduced to 0.80 to provide ~4GB headroom during model loading
MAX_NUM_SEQS=2  # Reduced to 2 concurrent requests for memory stability

# Multimodal input limits (JSON format required by vLLM 0.10+)
LIMIT_MM_PER_PROMPT='{"image": 4, "video": 1}'

# Default generation parameters (caller can override)
TEMPERATURE=0.7
TOP_P=0.95
TOP_K=20
MAX_TOKENS=8192

# Check if CUDA is available
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}Error: nvidia-smi not found. CUDA may not be installed correctly.${NC}"
    exit 1
fi

# Check GPU availability
GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
echo -e "${GREEN}Detected $GPU_COUNT GPU(s)${NC}"

if [ "$GPU_COUNT" -lt "$TENSOR_PARALLEL_SIZE" ]; then
    echo -e "${RED}Error: Requested $TENSOR_PARALLEL_SIZE GPUs but only $GPU_COUNT available${NC}"
    echo -e "${YELLOW}This model requires 8x H100 GPUs (236B parameters)${NC}"
    echo -e "${YELLOW}Allocate GPUs using: salloc -p p_naresh --job-name=qwen-vl --gres=gpu:8 --mem=320G --cpus-per-task=32 --time=24:00:00${NC}"
    exit 1
fi

# Display detailed GPU information
echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}GPU Memory Information${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

# Get GPU details for the GPUs we'll use
for i in $(seq 0 $((TENSOR_PARALLEL_SIZE - 1))); do
    GPU_INFO=$(nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits -i $i)
    GPU_INDEX=$(echo $GPU_INFO | awk -F',' '{print $1}')
    GPU_NAME=$(echo $GPU_INFO | awk -F',' '{print $2}' | xargs)
    GPU_TOTAL=$(echo $GPU_INFO | awk -F',' '{print $3}' | xargs)
    GPU_USED=$(echo $GPU_INFO | awk -F',' '{print $4}' | xargs)
    GPU_FREE=$(echo $GPU_INFO | awk -F',' '{print $5}' | xargs)
    
    echo -e "GPU $GPU_INDEX: ${GPU_NAME}"
    echo -e "  Total: ${GPU_TOTAL} MiB  |  Used: ${GPU_USED} MiB  |  Free: ${GPU_FREE} MiB"
done

# Calculate total VRAM
TOTAL_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | head -1)
TOTAL_VRAM_ALL=$((TOTAL_VRAM * TENSOR_PARALLEL_SIZE))
USABLE_VRAM=$(echo "scale=0; $TOTAL_VRAM_ALL * $GPU_MEMORY_UTIL / 1" | bc)

echo ""
echo -e "${YELLOW}Total VRAM across $TENSOR_PARALLEL_SIZE GPUs: $TOTAL_VRAM_ALL MiB (~$((TOTAL_VRAM_ALL / 1024)) GB)${NC}"
echo -e "${YELLOW}Usable VRAM (${GPU_MEMORY_UTIL} utilization): $USABLE_VRAM MiB (~$((USABLE_VRAM / 1024)) GB)${NC}"
echo ""

# Estimate memory requirements
MODEL_WEIGHTS_GB=472
KV_CACHE_GB=$((MAX_MODEL_LEN * MAX_NUM_SEQS / 4096))  # Rough estimate
TOTAL_REQUIRED_GB=$((MODEL_WEIGHTS_GB + KV_CACHE_GB))

echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}Memory Requirements Estimate${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "Model Weights: ~${MODEL_WEIGHTS_GB} GB (bfloat16)"
echo -e "KV Cache (est): ~${KV_CACHE_GB} GB (${MAX_MODEL_LEN} tokens × ${MAX_NUM_SEQS} seqs)"
echo -e "Total Required: ~${TOTAL_REQUIRED_GB} GB"
echo -e "Available:      ~$((USABLE_VRAM / 1024)) GB"

if [ $((USABLE_VRAM / 1024)) -lt $TOTAL_REQUIRED_GB ]; then
    echo -e "${RED}⚠️  WARNING: Available VRAM may be insufficient!${NC}"
    echo -e "${YELLOW}Consider reducing GPU_MEMORY_UTIL, MAX_MODEL_LEN, or MAX_NUM_SEQS${NC}"
else
    echo -e "${GREEN}✓ Available VRAM appears sufficient${NC}"
fi
echo ""

# Check if port is already in use
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1 ; then
    echo -e "${RED}Error: Port $PORT is already in use${NC}"
    echo "Please stop the existing service or choose a different port"
    exit 1
fi

# Check if model exists locally
if [ ! -d "$MODEL_PATH" ] || [ ! "$(ls -A $MODEL_PATH)" ]; then
    echo -e "${RED}Error: Model not found at $MODEL_PATH${NC}"
    echo "Please ensure model weights are downloaded"
    echo "Run: ./download_model.sh"
    exit 1
fi

echo -e "${GREEN}Model found at: $MODEL_PATH${NC}"

# Create logs directory if it doesn't exist
mkdir -p /home/naresh/qwen3-vl-service/logs

echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}Service Configuration${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}Model Settings:${NC}"
echo "  Path: $MODEL_PATH"
echo "  Architecture: Qwen3VLMoeForConditionalGeneration (MoE)"
echo "  Total Parameters: 236B | Active per forward: ~22B"
echo "  Data Type: $DTYPE"
echo ""
echo -e "${YELLOW}Server Settings:${NC}"
echo "  Host: $HOST"
echo "  Port: $PORT"
echo "  vLLM Engine: V${VLLM_USE_V1} ($([ "$VLLM_USE_V1" = "0" ] && echo "Legacy - Memory Efficient" || echo "New"))"
echo ""
echo -e "${YELLOW}GPU Configuration:${NC}"
echo "  Tensor Parallel Size: $TENSOR_PARALLEL_SIZE GPUs"
echo "  GPU Memory Utilization: ${GPU_MEMORY_UTIL} ($(echo "scale=0; $TOTAL_VRAM * $GPU_MEMORY_UTIL / 1024 / 1" | bc) GB per GPU)"
echo ""
echo -e "${YELLOW}Capacity Settings:${NC}"
echo "  Max Model Length: $MAX_MODEL_LEN tokens"
echo "  Max Concurrent Sequences: $MAX_NUM_SEQS"
echo "  Multimodal Limits: $LIMIT_MM_PER_PROMPT"
echo ""
echo -e "${YELLOW}Generation Defaults:${NC}"
echo "  Temperature: $TEMPERATURE | Top-P: $TOP_P | Top-K: $TOP_K"
echo "  Max Tokens: $MAX_TOKENS"
echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}Starting vLLM Server...${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo -e "${YELLOW}📍 Service URL: http://localhost:$PORT${NC}"
echo -e "${YELLOW}📄 Logs: /home/naresh/qwen3-vl-service/logs/service.log${NC}"
echo -e "${YELLOW}⏱️  Model loading typically takes 5-10 minutes...${NC}"
echo ""

# Start vLLM server with logging (output to both console and log file)
vllm serve "$MODEL_PATH" \
#   --enforce-eager \
#   --cpu-offload-gb=10 \
  --port "$PORT" \
  --host "$HOST" \
  --dtype "$DTYPE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
  --gpu-memory-utilization "$GPU_MEMORY_UTIL" \
#   --load-format safetensors \
  --trust-remote-code \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT" \
  2>&1 | tee /home/naresh/qwen3-vl-service/logs/service.log
