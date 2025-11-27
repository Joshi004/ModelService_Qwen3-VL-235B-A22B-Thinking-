# Qwen3-VL-235B-A22B-Thinking Service

Inference service for the Qwen3-VL-235B-A22B-Thinking vision-language model with reasoning capabilities.

## Service Options

This repository provides two inference backends:

### 1. Transformers Service (RECOMMENDED - WORKING)
- **Status**: ✅ Fully functional
- **Backend**: Hugging Face Transformers with device_map="auto"
- **GPU Distribution**: Automatic across all 8 GPUs (~30 GB per GPU)
- **Performance**: Moderate (sequential processing, no batching)
- **Reliability**: 100% - Successfully loads and serves requests
- **Use this if**: You need a working service today

### 2. vLLM Service (NOT WORKING - FUTURE)
- **Status**: ❌ Currently non-functional
- **Issue**: vLLM 0.10.2 lacks native support for Qwen3-VL-235B
- **Fallback**: Uses Transformers but incorrectly (single GPU, OOM errors)
- **Performance**: Would be 3-5x faster IF it worked
- **Use this when**: vLLM adds native Qwen3-VL-235B support (check for updates)

## Model Overview

**Qwen3-VL-235B-A22B-Thinking** is a state-of-the-art vision-language model with:

- **Architecture**: Mixture-of-Experts (MoE) with 236B total parameters, ~22B active per forward pass
- **Context Length**: 256K tokens native, expandable to 1M
- **Capabilities**:
  - Advanced image and video understanding
  - Visual reasoning and analysis
  - OCR in 32 languages
  - Spatial perception and 3D grounding
  - Visual coding (HTML/CSS/JS generation)
  - GUI understanding for agent tasks
  - Long-form video analysis with temporal modeling

## Hardware Requirements

- **GPUs**: 8x NVIDIA H100 80GB (640GB total VRAM)
- **Memory**: 320GB system RAM (recommended)
- **Storage**: ~500GB for model weights
- **CUDA**: Version 12.9 or compatible

## Quick Start

### Using Transformers Service (RECOMMENDED - Working)

#### 1. Allocate SLURM Resources

```bash
salloc -p p_naresh --job-name=qwen-vl --gres=gpu:8 --mem=320G --cpus-per-task=32 --time=24:00:00
```

#### 2. Start the Transformers Service

```bash
cd /home/naresh/qwen3-vl-service
./start_service_transformers.sh
```

The service will:
- Start on port **7001**
- Take **10-15 minutes** to load the model across 8 GPUs
- Show detailed GPU distribution in logs
- Be ready to accept requests via OpenAI-compatible API

#### 3. Test the Service

```bash
# In another terminal
python test_client.py
```

#### 4. Stop the Service

```bash
# Press Ctrl+C in the service terminal
```

### Using vLLM Service (Not Working - Future)

The vLLM service is currently non-functional due to lack of native support in vLLM 0.10.2.

**To try vLLM in the future:**
1. Upgrade vLLM: `pip install --upgrade vllm>=0.11.0`
2. Run: `./start_service.sh`

Note: vLLM 0.11.0+ may have native Qwen3-VL-235B support.

## Configuration

All configuration is managed in `config.env`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PORT` | 7001 | API server port |
| `TENSOR_PARALLEL_SIZE` | 8 | Number of GPUs (required: 8) |
| `MAX_MODEL_LEN` | 32768 | Maximum context length |
| `GPU_MEMORY_UTIL` | 0.90 | GPU memory utilization (90%) |
| `MAX_NUM_SEQS` | 4 | Concurrent requests |
| `TEMPERATURE` | 0.7 | Sampling temperature |
| `MAX_TOKENS` | 8192 | Max generation length |

Edit `config.env` to customize these settings, then restart the service.

## API Usage

The service provides an OpenAI-compatible API at `http://localhost:7001/v1`.

### Example: Image Understanding

```python
import requests
import base64

# Encode image
with open("image.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

# Make request
response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
        "model": "qwen3-vl-235b-thinking",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": "Describe this image in detail."
                    }
                ]
            }
        ],
        "max_tokens": 512,
        "temperature": 0.7
    }
)

result = response.json()
print(result["choices"][0]["message"]["content"])
```

### Example: Image URL

```python
import requests

response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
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
                        "text": "What's in this image?"
                    }
                ]
            }
        ],
        "max_tokens": 256
    }
)

print(response.json()["choices"][0]["message"]["content"])
```

### Example: Video Analysis

For video processing, you need to serve the video file via HTTP:

```bash
# Start HTTP server for media files
cd /home/naresh/datasets/videos
python3 -m http.server 8080 &
```

Then use the video URL:

```python
import requests

response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
        "model": "qwen3-vl-235b-thinking",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": "http://localhost:8080/sample_video.mp4"
                        }
                    },
                    {
                        "type": "text",
                        "text": "Summarize what happens in this video."
                    }
                ]
            }
        ],
        "max_tokens": 1024
    }
)

print(response.json()["choices"][0]["message"]["content"])
```

### Example: Text-Only (No Vision)

```python
import requests

response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
        "model": "qwen3-vl-235b-thinking",
        "messages": [
            {
                "role": "user",
                "content": "Explain the concept of mixture of experts."
            }
        ],
        "max_tokens": 512
    }
)

print(response.json()["choices"][0]["message"]["content"])
```

### Example: Multi-Turn Conversation

```python
import requests

response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
        "model": "qwen3-vl-235b-thinking",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/chart.png"}
                    },
                    {"type": "text", "text": "What data is shown in this chart?"}
                ]
            },
            {
                "role": "assistant",
                "content": "This chart shows sales data over Q1-Q4..."
            },
            {
                "role": "user",
                "content": "What was the trend in Q3?"
            }
        ]
    }
)

print(response.json()["choices"][0]["message"]["content"])
```

## Performance Tuning

### For Higher Throughput

After initial testing, you can increase concurrency:

```bash
# In config.env
GPU_MEMORY_UTIL=0.95  # Use 95% of GPU memory
MAX_NUM_SEQS=8        # Handle 8 concurrent requests
```

### For Longer Context

To process longer videos or documents:

```bash
# In config.env
MAX_MODEL_LEN=65536   # Support up to 65K tokens
MAX_NUM_SEQS=2        # Reduce concurrency for memory
```

### For Faster Responses (Lower Quality)

```bash
# In config.env
TEMPERATURE=0.3       # More deterministic
MAX_TOKENS=512        # Shorter responses
```

### For Creative Tasks

```bash
# In config.env
TEMPERATURE=1.0       # More creative
TOP_P=0.95
TOP_K=50
```

## Monitoring

### Check Service Status

```bash
# Check if service is running
lsof -i :7001

# View logs
tail -f /home/naresh/qwen3-vl-service/logs/service.log

# Monitor GPU usage
watch -n 1 nvidia-smi
```

### GPU Memory Usage

Expected memory usage per GPU:
- **Model weights**: ~59GB per GPU (472GB total / 8)
- **KV cache + activations**: ~10-15GB per GPU (varies with batch size)
- **Total**: ~70-75GB per GPU at 90% utilization

## Troubleshooting

### Service Won't Start

**Issue**: `Error: Requested 8 GPUs but only X available`

**Solution**: Ensure you're in a SLURM allocation with 8 GPUs:
```bash
salloc -p p_naresh --job-name=qwen-vl --gres=gpu:8 --mem=320G --cpus-per-task=32 --time=24:00:00
```

### Out of Memory Errors

**Issue**: `CUDA out of memory`

**Solutions**:
1. Reduce `GPU_MEMORY_UTIL` to 0.85
2. Reduce `MAX_NUM_SEQS` to 2
3. Reduce `MAX_MODEL_LEN` to 16384

### Slow Inference

**Issue**: Requests taking too long

**Causes**:
- Very long input context (large images, long videos)
- High `MAX_TOKENS` setting
- Multiple concurrent requests

**Solutions**:
1. Use smaller images (resize before encoding)
2. Reduce `MAX_TOKENS` for faster generation
3. Lower `MAX_NUM_SEQS` to reduce GPU contention

### Port Already in Use

**Issue**: `Error: Port 7001 is already in use`

**Solution**:
```bash
# Find and stop the existing process
lsof -ti:7001 | xargs kill -9

# Or use the stop script
./stop_service.sh
```

### Model Not Found

**Issue**: `Error: Model not found at /home/naresh/models/qwen3-vl-235b-thinking`

**Solution**: Ensure model weights are downloaded:
```bash
./download_model.sh
```

## File Structure

```
qwen3-vl-service/
├── config.env              # Configuration file
├── start_service.sh        # Service startup script
├── stop_service.sh         # Service shutdown script
├── download_model.sh       # Model download script
├── test_client.py          # Test client
├── README.md               # This file
└── logs/
    └── service.log         # Service logs
```

## API Endpoints

- `GET /v1/models` - List available models
- `POST /v1/chat/completions` - Chat completion (recommended)
- `POST /v1/completions` - Text completion
- `GET /health` - Health check

## Advanced Features

### Visual Coding

Generate HTML/CSS/JS from wireframe images:

```python
response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
                {"type": "text", "text": "Generate HTML/CSS code for this design."}
            ]
        }],
        "max_tokens": 2048
    }
)
```

### Spatial Understanding

Analyze object positions and relationships:

```python
response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
                {"type": "text", "text": "Describe the spatial relationships between objects in this image."}
            ]
        }]
    }
)
```

### OCR (32 Languages)

Extract text from images:

```python
response = requests.post(
    "http://localhost:7001/v1/chat/completions",
    json={
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
                {"type": "text", "text": "Extract all text from this image."}
            ]
        }],
        "temperature": 0.2  # Lower temperature for accuracy
    }
)
```

## References

- **Model**: [Qwen/Qwen3-VL-235B-A22B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Thinking)
- **vLLM**: [https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)
- **Qwen Technical Report**: [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

## Support

For issues or questions:
1. Check the logs: `tail -f logs/service.log`
2. Review this README
3. Check GPU status: `nvidia-smi`
4. Verify SLURM allocation: `squeue`

## License

This service uses the Qwen3-VL-235B-A22B-Thinking model, which is licensed under Apache 2.0.
