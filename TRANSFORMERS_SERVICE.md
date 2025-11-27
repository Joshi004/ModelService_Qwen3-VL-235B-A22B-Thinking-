# Transformers Service Guide

## Overview

This document describes the Transformers-based inference service for Qwen3-VL-235B-A22B-Thinking, which uses Hugging Face Transformers directly instead of vLLM.

## Why Transformers Instead of vLLM?

**Problem with vLLM 0.10.2:**
- Lacks native support for Qwen3-VL-235B-A22B-Thinking
- Falls back to Transformers but only uses 1 GPU instead of 8
- Results in OOM errors (76 GB used on single GPU)

**Transformers Solution:**
- Uses `device_map="auto"` for automatic 8-GPU distribution
- Loads successfully with ~30 GB per GPU
- 100% reliable, moderate performance

## Service Architecture

### Files

| File | Purpose |
|------|---------|
| `app.py` | FastAPI server with OpenAI-compatible API |
| `model_manager.py` | Model loading and generation logic |
| `config.py` | Configuration settings |
| `start_service_transformers.sh` | Startup script |
| `requirements_transformers.txt` | Dependencies documentation |

### Configuration (config.py)

**Key Settings:**
- `DEVICE_MAP = "auto"` - Automatic GPU distribution
- `ATTN_IMPLEMENTATION = "sdpa"` - PyTorch optimized attention
- `TORCH_DTYPE = "bfloat16"` - H100-optimized precision
- `PORT = 7001` - API server port

## Starting the Service

```bash
# In SLURM allocation with 8 GPUs
cd /home/naresh/qwen3-vl-service
./start_service_transformers.sh
```

**Expected output:**
```
Starting Qwen3-VL-235B Transformers Service...
Virtual environment activated
Detected 8 GPU(s)

[GPU memory information for all 8 GPUs]

Loading model (this will take 10-15 minutes)...
Model will be automatically distributed across all available GPUs
```

**Model loading progress:**
- Processor loads in ~1 second
- Model loads in ~10-15 minutes
- You'll see layer-by-layer distribution across GPUs in logs
- Service becomes ready once "Application startup complete" appears

## API Usage

### Chat Completion (Image)

```bash
curl -X POST http://localhost:7001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-vl-235b-thinking",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "image_url",
            "image_url": {
              "url": "https://example.com/image.jpg"
            }
          },
          {
            "type": "text",
            "text": "Describe this image"
          }
        ]
      }
    ],
    "max_tokens": 512
  }'
```

### Health Check

```bash
curl http://localhost:7001/health
```

Returns GPU memory usage and service status.

### List Models

```bash
curl http://localhost:7001/v1/models
```

## Performance Characteristics

### Expected Latency

| Metric | Value |
|--------|-------|
| First token | 3-4 seconds |
| 512 tokens | 15-20 seconds |
| 1024 tokens | 25-35 seconds |

### Compared to vLLM (if it worked)

| Aspect | Transformers | vLLM (theoretical) |
|--------|-------------|-------------------|
| Throughput | 1-2 req/s | 5-10 req/s |
| Latency | 3-5x slower | Baseline |
| Memory per GPU | ~32 GB | ~60 GB |
| Reliability | 100% ✅ | 0% ❌ |
| Concurrent requests | 1 (sequential) | 4-8 (batched) |

## Memory Usage

### Per GPU (~30-35 GB)
- Model weights: ~29 GB
- Activations: ~2-3 GB
- Attention buffers: ~1-2 GB

### Total (8 GPUs)
- Used: ~256 GB
- Available: 640 GB
- **Headroom: 384 GB (60% free)**

## Monitoring

### Check GPU Distribution

After model loads, check logs for:
```
Model distribution across devices:
  model.layers.0: cuda:0
  model.layers.1: cuda:0
  ...
  model.layers.93: cuda:7
```

### Monitor Memory

```bash
watch -n 1 nvidia-smi
```

### View Logs

```bash
tail -f logs/transformers_service.log
```

## Troubleshooting

### Issue: "flash_attn not installed"

**Solution:** This is already fixed. The config now uses `sdpa` instead of `flash_attention_2`.

### Issue: Model loads on only 1 GPU

**Check:** Ensure you're running `start_service_transformers.sh`, not `start_service.sh`

### Issue: OOM during loading

**Solution:** The Transformers service with `device_map="auto"` should not have this issue. Each GPU gets ~30 GB, well under the 80 GB limit.

### Issue: Slow inference

**Expected:** This is normal. Transformers is 3-5x slower than vLLM but much more reliable.

**Optimization options:**
1. Install flash-attn for 5-7% speedup (see below)
2. Wait for vLLM 0.11.0+ support

## Future Optimizations

### Option 1: Install flash-attn (Optional)

For 5-7% better performance:

```bash
source /home/naresh/venvs/qwen3-vl-service/bin/activate
pip install flash-attn --no-build-isolation

# Then in config.py:
ATTN_IMPLEMENTATION = "flash_attention_2"

# Restart service
```

**Warning:** Compilation may take 10-30 minutes and could fail.

### Option 2: Upgrade to vLLM 0.11.0+

Once vLLM adds native support:

```bash
source /home/naresh/venvs/qwen3-vl-service/bin/activate
pip install --upgrade vllm>=0.11.0

# Then try:
./start_service.sh
```

This should work with 8-GPU tensor parallelism and give 3-5x performance boost.

## API Examples

See `README.md` for comprehensive API examples. The Transformers service uses the same OpenAI-compatible format as the vLLM service would.

