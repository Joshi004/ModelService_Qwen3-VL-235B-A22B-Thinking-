"""
Model Manager for Qwen3-VL-235B-A22B-Thinking
Handles model loading, lifecycle, and generation
"""

import torch
import logging
import asyncio
from typing import Optional, List, Dict, Any
from transformers import Qwen3VLMoeForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import time

logger = logging.getLogger(__name__)


class ModelManager:
    """Singleton manager for Qwen3-VL model"""
    
    _instance = None
    _lock = asyncio.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
            
        self.model: Optional[Qwen3VLMoeForConditionalGeneration] = None
        self.processor: Optional[AutoProcessor] = None
        self.generation_lock = asyncio.Lock()
        self._initialized = True
        logger.info("ModelManager initialized")
    
    async def load_model(
        self,
        model_path: str,
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
        attn_implementation: str = "flash_attention_2",
        low_cpu_mem_usage: bool = True
    ):
        """Load the model with automatic multi-GPU distribution"""
        
        if self.model is not None:
            logger.info("Model already loaded")
            return
        
        logger.info(f"Loading model from {model_path}")
        logger.info(f"Configuration: dtype={torch_dtype}, device_map={device_map}, "
                   f"attn_implementation={attn_implementation}")
        
        start_time = time.time()
        
        try:
            # Convert dtype string to torch dtype
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            torch_dtype_obj = dtype_map.get(torch_dtype, torch.bfloat16)
            
            # Load processor first (lightweight)
            logger.info("Loading processor...")
            self.processor = AutoProcessor.from_pretrained(model_path)
            logger.info("Processor loaded successfully")
            
            # Load model with device_map="auto" for multi-GPU distribution
            logger.info("Loading model (this will take 10-15 minutes)...")
            logger.info("Model will be automatically distributed across all available GPUs")
            
            self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch_dtype_obj,
                device_map=device_map,
                attn_implementation=attn_implementation,
                low_cpu_mem_usage=low_cpu_mem_usage,
                trust_remote_code=True
            )
            
            elapsed = time.time() - start_time
            logger.info(f"Model loaded successfully in {elapsed:.2f} seconds")
            
            # Log GPU distribution
            if hasattr(self.model, 'hf_device_map'):
                logger.info("Model distribution across devices:")
                for module, device in self.model.hf_device_map.items():
                    logger.info(f"  {module}: {device}")
            
            # Log GPU memory usage
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    allocated = torch.cuda.memory_allocated(i) / 1e9
                    reserved = torch.cuda.memory_reserved(i) / 1e9
                    logger.info(f"GPU {i}: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}", exc_info=True)
            raise
    
    async def generate(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        stream: bool = False
    ) -> Dict[str, Any]:
        """Generate response from messages"""
        
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        async with self.generation_lock:
            try:
                logger.info(f"Processing generation request (stream={stream})")
                start_time = time.time()
                
                # Process vision info (handles images/videos in messages)
                image_inputs, video_inputs = process_vision_info(messages)
                
                # Apply chat template
                text = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                # Prepare inputs
                inputs = self.processor(
                    text=[text],
                    images=image_inputs if image_inputs else None,
                    videos=video_inputs if video_inputs else None,
                    padding=True,
                    return_tensors="pt"
                )
                
                # Move inputs to appropriate device
                inputs = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v 
                         for k, v in inputs.items()}
                
                # Generate
                logger.info("Generating response...")
                with torch.no_grad():
                    generated_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        do_sample=temperature > 0,
                        pad_token_id=self.processor.tokenizer.pad_token_id,
                        eos_token_id=self.processor.tokenizer.eos_token_id,
                    )
                
                # Decode response
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] 
                    for in_ids, out_ids in zip(inputs['input_ids'], generated_ids)
                ]
                
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )[0]
                
                elapsed = time.time() - start_time
                
                # Calculate token counts
                prompt_tokens = inputs['input_ids'].shape[1]
                completion_tokens = generated_ids_trimmed[0].shape[0]
                
                logger.info(f"Generation completed in {elapsed:.2f}s "
                           f"({prompt_tokens} prompt + {completion_tokens} completion tokens)")
                
                return {
                    "text": output_text,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "generation_time": elapsed
                }
                
            except Exception as e:
                logger.error(f"Generation failed: {e}", exc_info=True)
                raise
    
    def get_memory_usage(self) -> Dict[str, Any]:
        """Get current GPU memory usage"""
        if not torch.cuda.is_available():
            return {}
        
        memory_info = {}
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1e9
            reserved = torch.cuda.memory_reserved(i) / 1e9
            total = torch.cuda.get_device_properties(i).total_memory / 1e9
            
            memory_info[f"gpu_{i}"] = {
                "allocated_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "total_gb": round(total, 2),
                "utilization_pct": round((allocated / total) * 100, 1)
            }
        
        return memory_info
    
    def is_loaded(self) -> bool:
        """Check if model is loaded"""
        return self.model is not None and self.processor is not None

