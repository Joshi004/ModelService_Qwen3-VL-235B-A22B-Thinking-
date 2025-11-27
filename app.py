"""
Qwen3-VL-235B-A22B-Thinking Service
Transformers-based FastAPI server with OpenAI-compatible API
"""

import logging
import time
import asyncio
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional, Union
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from model_manager import ModelManager
import config

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# Pydantic models for API
class Message(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = Field(default=config.DEFAULT_MAX_TOKENS)
    temperature: Optional[float] = Field(default=config.DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=config.DEFAULT_TOP_P, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=config.DEFAULT_TOP_K, ge=1)
    stream: Optional[bool] = False
    n: Optional[int] = 1


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "qwen"


# Lifespan context manager for model loading
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    
    # Startup: Load model
    logger.info(f"Starting {config.SERVICE_NAME} v{config.SERVICE_VERSION}")
    logger.info(f"Model path: {config.MODEL_PATH}")
    
    model_manager = ModelManager()
    
    try:
        await model_manager.load_model(
            model_path=config.MODEL_PATH,
            torch_dtype=config.TORCH_DTYPE,
            device_map=config.DEVICE_MAP,
            attn_implementation=config.ATTN_IMPLEMENTATION,
            low_cpu_mem_usage=config.LOW_CPU_MEM_USAGE
        )
        logger.info("Service ready to accept requests")
        
        # Log memory usage
        memory_usage = model_manager.get_memory_usage()
        logger.info(f"GPU Memory Usage: {memory_usage}")
        
    except Exception as e:
        logger.error(f"Failed to load model during startup: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down service...")


# Create FastAPI app
app = FastAPI(
    title=config.SERVICE_NAME,
    version=config.SERVICE_VERSION,
    lifespan=lifespan
)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": config.SERVICE_NAME,
        "version": config.SERVICE_VERSION,
        "model": config.MODEL_NAME,
        "status": "running"
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    model_manager = ModelManager()
    
    if not model_manager.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": True,
        "gpu_memory": model_manager.get_memory_usage()
    }


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)"""
    return {
        "object": "list",
        "data": [
            {
                "id": config.MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "qwen",
                "permission": [],
                "root": config.MODEL_NAME,
                "parent": None
            }
        ]
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """
    OpenAI-compatible chat completions endpoint
    
    Supports:
    - Text-only messages
    - Image inputs (URL or base64)
    - Video inputs (URL)
    - Multi-turn conversations
    """
    
    model_manager = ModelManager()
    
    if not model_manager.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Convert Pydantic messages to dict format expected by qwen_vl_utils
    messages = [
        {"role": msg.role, "content": msg.content}
        for msg in request.messages
    ]
    
    try:
        # Generate response
        result = await model_manager.generate(
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stream=request.stream
        )
        
        # Format OpenAI-compatible response
        response_id = f"chatcmpl-{int(time.time())}"
        
        response = {
            "id": response_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result["text"]
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["total_tokens"]
            }
        }
        
        return response
        
    except Exception as e:
        logger.error(f"Chat completion failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get service statistics"""
    model_manager = ModelManager()
    
    return {
        "service": config.SERVICE_NAME,
        "version": config.SERVICE_VERSION,
        "model": config.MODEL_NAME,
        "model_loaded": model_manager.is_loaded(),
        "gpu_memory": model_manager.get_memory_usage(),
        "config": {
            "max_concurrent_requests": config.MAX_CONCURRENT_REQUESTS,
            "default_max_tokens": config.DEFAULT_MAX_TOKENS,
            "default_temperature": config.DEFAULT_TEMPERATURE
        }
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": {"message": str(exc), "type": type(exc).__name__}}
    )


if __name__ == "__main__":
    logger.info(f"Starting {config.SERVICE_NAME} on {config.HOST}:{config.PORT}")
    
    uvicorn.run(
        "app:app",
        host=config.HOST,
        port=config.PORT,
        workers=config.WORKERS,
        log_level=config.LOG_LEVEL.lower(),
        access_log=True
    )

