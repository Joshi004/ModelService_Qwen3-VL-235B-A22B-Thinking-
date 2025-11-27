# vLLM 0.11.0 Upgrade - Implementation Summary

**Date**: November 26, 2025
**Status**: ✅ Upgrade Complete - Ready for Testing

---

## What Was Completed

### ✅ Phase 1: Research & Verification
- Confirmed vLLM 0.11.0 has native Qwen3-VL support
- Verified V1 engine is auto-detected (V0 completely removed)
- Identified required dependency: `qwen-vl-utils==0.0.14`

### ✅ Phase 2: Pre-Upgrade Preparation
1. **Backup Created**: `config.env.backup` saved successfully
2. **Separate Configuration Files Created**:
   - `config_vllm.env` - vLLM-specific configuration
   - **Key Change**: VLLM_USE_V1 variable **removed entirely** (auto-detection)
   - All other settings preserved from original config.env
3. **Port 7001 Verified**: No existing service running
4. **Requirements Documented**: `requirements_vllm.txt` created

### ✅ Phase 3: vLLM Upgrade & Configuration
1. **Dependencies Installed**:
   - `qwen-vl-utils==0.0.14` ✓
   - `accelerate` ✓
2. **vLLM Upgraded**: 0.10.2 → 0.11.0 ✓
3. **New Startup Script Created**: `start_service_vllm.sh`
   - Sources `config_vllm.env` instead of `config.env`
   - Does NOT set VLLM_USE_V1 (allows auto-detection)
   - Made executable with proper permissions
4. **Installation Verified**:
   ```
   vllm: 0.11.0 ✓
   qwen-vl-utils: 0.0.14 ✓
   ```

---

## Key Configuration Changes

### File Structure
```
qwen3-vl-service/
├── config.env                    # Original (transformer service)
├── config.env.backup             # Backup
├── config_vllm.env              # NEW - vLLM service (V1 auto-detect)
├── start_service.sh             # Original (transformer service)
├── start_service_transformers.sh # Transformer service
├── start_service_vllm.sh        # NEW - vLLM 0.11.0 service
├── requirements_transformers.txt # Transformer dependencies
├── requirements_vllm.txt        # NEW - vLLM dependencies
└── logs/
    ├── transformers_service.log
    └── vllm_service.log         # Will be created on startup
```

### Configuration Differences

**config.env (Transformer):**
```bash
export VLLM_USE_V1=0  # Legacy setting for old vLLM
```

**config_vllm.env (vLLM 0.11.0):**
```bash
# VLLM_USE_V1 NOT SET - V1 auto-detected
# All other settings identical
```

---

## How to Start vLLM Service

### Step 1: Allocate GPU Resources

**Important**: This model requires 8x H100 GPUs (236B parameters, 472GB in bfloat16)

```bash
salloc -p p_naresh \
  --job-name=qwen-vl-vllm \
  --gres=gpu:8 \
  --mem=320G \
  --cpus-per-task=32 \
  --time=24:00:00
```

### Step 2: Start the vLLM Service

Once GPUs are allocated:

```bash
cd /home/naresh/qwen3-vl-service
./start_service_vllm.sh
```

### Step 3: Monitor Model Loading

- **Expected Load Time**: 5-10 minutes
- **Service URL**: http://localhost:7001
- **Logs**: `/home/naresh/qwen3-vl-service/logs/vllm_service.log`

---

## Testing Plan

Once the service starts successfully, run these tests:

### 1. Health Check
```bash
curl http://localhost:7001/health
```

Expected: `{"status": "healthy"}`

### 2. List Models
```bash
curl http://localhost:7001/v1/models
```

Expected: Model information including `qwen3-vl-235b-thinking`

### 3. Text-Only Inference Test
```bash
curl -X POST http://localhost:7001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-vl-235b-thinking",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "max_tokens": 100
  }'
```

### 4. Image Understanding Test

Create a test script (`test_vllm_image.py`):

```python
import requests
import base64

# Load and encode an image
with open("test_image.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
        "model": "qwen3-vl-235b-thinking",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": "Describe this image in detail."}
            ]
        }],
        "max_tokens": 512
    }
)

print(response.json()["choices"][0]["message"]["content"])
```

### 5. Performance Benchmark

Compare inference speed with transformer baseline:
- Measure tokens/second
- Test concurrent requests (MAX_NUM_SEQS=4)
- Expected: 3-5x faster than transformers

---

## Rollback Plan

If vLLM 0.11.0 doesn't work as expected:

```bash
# 1. Stop the vLLM service (Ctrl+C)

# 2. Downgrade vLLM
cd /home/naresh/qwen3-vl-service
source /home/naresh/venvs/qwen3-vl-service/bin/activate
pip install vllm==0.10.2

# 3. Restart transformer service
./start_service_transformers.sh
```

---

## Expected Performance Improvements

With vLLM 0.11.0 V1 engine:
- **Inference Speed**: 3-5x faster than transformers
- **Memory Efficiency**: Better KV cache management
- **Throughput**: Native batching support (MAX_NUM_SEQS=4)
- **Concurrent Requests**: Proper queuing and scheduling

---

## Technical Details

### V1 Engine Auto-Detection
- vLLM 0.11.0 automatically detects and uses V1 engine
- V0 engine has been completely removed
- **No manual configuration needed** (VLLM_USE_V1 not set)
- Explicitly setting VLLM_USE_V1 can cause compatibility issues

### Qwen3-VL Support
- Native support added in vLLM 0.11.0
- Requires `qwen-vl-utils==0.0.14` for vision processing
- Supports images and videos via multimodal inputs
- Maintains same API compatibility as transformer service

### Configuration Preserved
All settings from `config.env` are preserved in `config_vllm.env`:
- PORT=7001 (same as transformer service)
- TENSOR_PARALLEL_SIZE=8 (8x H100 GPUs)
- MAX_MODEL_LEN=32768 tokens
- MAX_NUM_SEQS=4 concurrent requests
- GPU_MEMORY_UTIL=0.90 (90% utilization)

---

## Files Modified/Created

### Created Files
1. `config_vllm.env` - vLLM-specific configuration
2. `start_service_vllm.sh` - vLLM startup script
3. `requirements_vllm.txt` - vLLM dependencies
4. `config.env.backup` - Original config backup
5. `VLLM_UPGRADE_SUMMARY.md` - This file

### Modified Files
None (all changes in new files to preserve rollback capability)

---

## Next Steps

1. **Allocate GPUs** via SLURM
2. **Start vLLM service**: `./start_service_vllm.sh`
3. **Monitor logs**: `tail -f logs/vllm_service.log`
4. **Run health check**: `curl http://localhost:7001/health`
5. **Run test scripts** to verify functionality
6. **Benchmark performance** vs transformer baseline
7. **Document results** in testing report

---

## Support & Troubleshooting

### Common Issues

**Issue**: Model not found
```bash
# Verify model path
ls -la /home/naresh/models/qwen3-vl-235b-thinking/
```

**Issue**: Port already in use
```bash
# Check what's using the port
lsof -i :7001

# Kill the process if needed
lsof -ti:7001 | xargs kill -9
```

**Issue**: Out of Memory
- Reduce `GPU_MEMORY_UTIL` to 0.85 in `config_vllm.env`
- Reduce `MAX_NUM_SEQS` to 2
- Reduce `MAX_MODEL_LEN` to 16384

**Issue**: vLLM engine errors
- Check vLLM version: `pip show vllm`
- Check logs: `cat logs/vllm_service.log`
- Verify qwen-vl-utils: `pip show qwen-vl-utils`

---

## Upgrade Summary

| Component | Before | After | Status |
|-----------|--------|-------|--------|
| vLLM Version | 0.10.2 | 0.11.0 | ✅ Upgraded |
| Engine | V0/V1 mixed | V1 only (auto) | ✅ Configured |
| Qwen3-VL Support | Fallback | Native | ✅ Supported |
| qwen-vl-utils | N/A | 0.0.14 | ✅ Installed |
| Config Files | config.env | config_vllm.env | ✅ Created |
| Startup Script | start_service.sh | start_service_vllm.sh | ✅ Created |

---

## Contact & Documentation

- **vLLM Documentation**: https://docs.vllm.ai/
- **vLLM v0.11.0 Release Notes**: https://github.com/vllm-project/vllm/releases/tag/v0.11.0
- **Qwen3-VL Model**: https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Thinking

---

**Upgrade Completed By**: AI Assistant  
**Date**: November 26, 2025  
**Ready for Testing**: Yes ✅

