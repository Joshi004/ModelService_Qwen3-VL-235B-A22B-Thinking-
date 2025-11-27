#!/bin/bash

# Qwen3-VL Model Download Script
# Downloads the Qwen3-VL-235B-A22B-Thinking model from HuggingFace

set -e

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

MODEL_ID="Qwen/Qwen3-VL-235B-A22B-Thinking"
MODEL_DIR="/home/naresh/models/qwen3-vl-235b-thinking"

echo -e "${GREEN}Qwen3-VL Model Download Script${NC}"
echo "=================================="
echo ""
echo "Model: $MODEL_ID"
echo "Destination: $MODEL_DIR"
echo ""
echo -e "${YELLOW}Warning: This model is ~500GB in size.${NC}"
echo "Ensure you have:"
echo "  - Sufficient disk space (~600GB free)"
echo "  - Stable internet connection"
echo "  - HuggingFace authentication (if required)"
echo ""
read -p "Continue? (y/N): " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Download cancelled."
    exit 0
fi

# Create model directory
mkdir -p "$MODEL_DIR"

# Check if huggingface-cli is available
if command -v huggingface-cli &> /dev/null; then
    echo -e "${GREEN}Using huggingface-cli to download model...${NC}"
    huggingface-cli download "$MODEL_ID" \
        --local-dir "$MODEL_DIR" \
        --local-dir-use-symlinks False \
        --resume-download
elif python3 -c "import huggingface_hub" 2>/dev/null; then
    echo -e "${GREEN}Using Python huggingface_hub to download model...${NC}"
    python3 << EOF
from huggingface_hub import snapshot_download
import os

print("Starting download...")
snapshot_download(
    "$MODEL_ID",
    local_dir="$MODEL_DIR",
    local_dir_use_symlinks=False,
    resume_download=True
)
print("Download complete!")
EOF
else
    echo -e "${RED}Error: Neither huggingface-cli nor huggingface_hub Python package found.${NC}"
    echo "Please install one of them:"
    echo "  pip install huggingface_hub"
    echo "  # or"
    echo "  pip install huggingface-cli"
    exit 1
fi

echo ""
echo -e "${GREEN}Model download completed!${NC}"
echo "Model location: $MODEL_DIR"
echo ""
echo "You can now start the service with:"
echo "  cd /home/naresh/qwen3-vl-service"
echo "  ./start_service.sh"

