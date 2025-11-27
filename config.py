"""
Configuration for Qwen3-VL-235B-A22B-Thinking Service
Transformers-based implementation
"""

import os
from pathlib import Path

# Model Configuration
MODEL_PATH = "/home/naresh/models/qwen3-vl-235b-thinking"
MODEL_NAME = "qwen3-vl-235b-thinking"

# Server Configuration
HOST = "0.0.0.0"
PORT = 7001
WORKERS = 1  # Single worker for model loading

# CUDA Configuration
CUDA_HOME = "/usr/local/cuda-12.9"
os.environ["CUDA_HOME"] = CUDA_HOME
os.environ["PATH"] = f"{CUDA_HOME}/bin:" + os.environ.get("PATH", "")
os.environ["LD_LIBRARY_PATH"] = f"{CUDA_HOME}/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")

# PyTorch Configuration
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Model Loading Configuration
TORCH_DTYPE = "bfloat16"
DEVICE_MAP = "auto"  # Automatically distribute across all available GPUs
ATTN_IMPLEMENTATION = "sdpa"  # Use PyTorch's optimized SDPA (no extra packages needed)
LOW_CPU_MEM_USAGE = True  # Reduce CPU memory during loading

# Generation Defaults
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20

# Request Configuration
MAX_CONCURRENT_REQUESTS = 1  # Process one request at a time initially
REQUEST_TIMEOUT = 300  # 5 minutes

# Logging
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "transformers_service.log"
LOG_LEVEL = "INFO"

# Service Metadata
SERVICE_VERSION = "1.0.0"
SERVICE_NAME = "Qwen3-VL-235B Transformers Service"

