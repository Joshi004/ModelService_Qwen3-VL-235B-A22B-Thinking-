# Quick Start Guide: vLLM 0.11.0 Service

## Step 1: Allocate GPUs

```bash
salloc -p p_naresh \
  --job-name=qwen-vl-vllm \
  --gres=gpu:8 \
  --mem=320G \
  --cpus-per-task=32 \
  --time=24:00:00
```

## Step 2: Start vLLM Service

```bash
cd /home/naresh/qwen3-vl-service
./start_service_vllm.sh
```

**Wait 5-10 minutes for model to load...**

## Step 3: Run Tests (in another terminal)

### Basic Tests
```bash
cd /home/naresh/qwen3-vl-service
python test_vllm_basic.py
```

### Image Understanding Tests
```bash
# Test with online images
python test_vllm_image.py

# Test with local image
python test_vllm_image.py /path/to/your/image.jpg
```

### Performance Benchmark
```bash
python test_vllm_performance.py
```

## Step 4: Monitor Service

```bash
# Watch logs
tail -f /home/naresh/qwen3-vl-service/logs/vllm_service.log

# Monitor GPU usage
watch -n 1 nvidia-smi
```

## Test with curl

```bash
# Health check
curl http://localhost:7001/health

# Simple text request
curl -X POST http://localhost:7001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-vl-235b-thinking",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 50
  }'
```

## Configuration Files

- **vLLM Config**: `config_vllm.env`
- **Transformer Config**: `config.env` (for rollback)
- **vLLM Startup**: `start_service_vllm.sh`
- **Transformer Startup**: `start_service_transformers.sh`

## Rollback to Transformers

If vLLM doesn't work:

```bash
# Stop vLLM (Ctrl+C)

# Downgrade vLLM
source /home/naresh/venvs/qwen3-vl-service/bin/activate
pip install vllm==0.10.2

# Start transformer service
./start_service_transformers.sh
```

## Documentation

- **Upgrade Summary**: `VLLM_UPGRADE_SUMMARY.md`
- **Full README**: `README.md`
- **Requirements**: `requirements_vllm.txt`

## Expected Performance

- **Inference Speed**: 3-5x faster than transformers
- **Concurrent Requests**: Supports 4 simultaneous requests
- **Model Loading**: 5-10 minutes on 8x H100
- **GPU Memory**: ~72GB per GPU (90% utilization)

---

**Upgrade Date**: November 26, 2025  
**vLLM Version**: 0.11.0  
**Status**: ✅ Ready to Test

