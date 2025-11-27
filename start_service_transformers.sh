#!/bin/bash

# Qwen3-VL-235B-A22B-Thinking Transformers Service Startup Script
# This script starts the Transformers-based FastAPI server

# Exit on any error
set -e

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting Qwen3-VL-235B Transformers Service...${NC}"
echo ""

# Set environment variables
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Set CUDA environment variables
export CUDA_HOME=/usr/local/cuda-12.9
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Activate virtual environment
source /home/naresh/venvs/qwen3-vl-service/bin/activate

echo -e "${YELLOW}Virtual environment activated${NC}"

# Service configuration
MODEL_PATH="/home/naresh/models/qwen3-vl-235b-thinking"
PORT=7001
HOST="0.0.0.0"

# Check if CUDA is available
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}Error: nvidia-smi not found. CUDA may not be installed correctly.${NC}"
    exit 1
fi

# Check GPU availability
GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
echo -e "${GREEN}Detected $GPU_COUNT GPU(s)${NC}"

if [ "$GPU_COUNT" -lt 8 ]; then
    echo -e "${YELLOW}Warning: Found $GPU_COUNT GPUs, but 8 are recommended for optimal performance${NC}"
    echo -e "${YELLOW}Model will use device_map='auto' to distribute across available GPUs${NC}"
fi

# Display detailed GPU information
echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}GPU Memory Information${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

for i in $(seq 0 $((GPU_COUNT - 1))); do
    GPU_INFO=$(nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits -i $i)
    GPU_INDEX=$(echo $GPU_INFO | awk -F',' '{print $1}')
    GPU_NAME=$(echo $GPU_INFO | awk -F',' '{print $2}' | xargs)
    GPU_TOTAL=$(echo $GPU_INFO | awk -F',' '{print $3}' | xargs)
    GPU_USED=$(echo $GPU_INFO | awk -F',' '{print $4}' | xargs)
    GPU_FREE=$(echo $GPU_INFO | awk -F',' '{print $5}' | xargs)
    
    echo -e "GPU $GPU_INDEX: ${GPU_NAME}"
    echo -e "  Total: ${GPU_TOTAL} MiB  |  Used: ${GPU_USED} MiB  |  Free: ${GPU_FREE} MiB"
done

TOTAL_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | head -1)
TOTAL_VRAM_ALL=$((TOTAL_VRAM * GPU_COUNT))

echo ""
echo -e "${YELLOW}Total VRAM across $GPU_COUNT GPUs: $TOTAL_VRAM_ALL MiB (~$((TOTAL_VRAM_ALL / 1024)) GB)${NC}"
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
    exit 1
fi

echo -e "${GREEN}Model found at: $MODEL_PATH${NC}"

# Create logs directory if it doesn't exist
mkdir -p /home/naresh/qwen3-vl-service/logs

echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}Service Configuration${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}Framework:${NC} Hugging Face Transformers (device_map='auto')"
echo -e "${YELLOW}Model:${NC} Qwen3-VL-235B-A22B-Thinking"
echo -e "${YELLOW}Architecture:${NC} MoE (236B total, ~22B active)"
echo -e "${YELLOW}Distribution:${NC} Automatic across $GPU_COUNT GPUs (~$((236 / GPU_COUNT))GB per GPU)"
echo -e "${YELLOW}Host:${NC} $HOST"
echo -e "${YELLOW}Port:${NC} $PORT"
echo -e "${YELLOW}Data Type:${NC} bfloat16"
echo -e "${YELLOW}Attention:${NC} Flash Attention 2"
echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}Important Notes${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}⏱️  Model loading will take 10-15 minutes${NC}"
echo -e "${YELLOW}📍 Service will be accessible at http://localhost:$PORT${NC}"
echo -e "${YELLOW}📄 Logs: /home/naresh/qwen3-vl-service/logs/transformers_service.log${NC}"
echo -e "${YELLOW}🔄 Processing: Sequential (1 request at a time)${NC}"
echo -e "${YELLOW}⚡ Performance: ~3-5x slower than vLLM but 100% reliable${NC}"
echo ""
echo -e "${GREEN}Starting service...${NC}"
echo ""

# Change to service directory
cd /home/naresh/qwen3-vl-service

# Start the FastAPI service
python3 app.py

