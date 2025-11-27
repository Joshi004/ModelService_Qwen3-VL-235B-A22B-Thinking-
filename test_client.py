#!/usr/bin/env python3
"""
Qwen3-VL-235B-A22B-Thinking Service Test Client

This script tests the vLLM service with various inputs:
- Image understanding
- Video analysis
- Multi-image processing
- Text-only queries

Usage:
    python test_client.py
"""

import os
import sys
import time
import base64
import requests
from pathlib import Path


# Configuration
API_BASE_URL = "http://localhost:7001/v1"
TIMEOUT = 300  # 5 minutes for large model responses


def encode_image_to_base64(image_path):
    """Encode an image file to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def test_health():
    """Test if the service is running."""
    print("=" * 80)
    print("Test 1: Health Check")
    print("=" * 80)
    
    try:
        response = requests.get(f"{API_BASE_URL}/models", timeout=10)
        response.raise_for_status()
        
        models = response.json()
        print(f"✓ Service is running")
        print(f"  Available models: {models}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"✗ Service health check failed: {e}")
        print("  Make sure the service is running: ./start_service.sh")
        return False


def test_image_url():
    """Test image understanding with a URL."""
    print("\n" + "=" * 80)
    print("Test 2: Image Understanding (URL)")
    print("=" * 80)
    
    payload = {
        "model": "qwen3-vl-235b-thinking",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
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
    
    try:
        print("Sending request...")
        start_time = time.time()
        
        response = requests.post(
            f"{API_BASE_URL}/chat/completions",
            json=payload,
            timeout=TIMEOUT
        )
        response.raise_for_status()
        
        elapsed = time.time() - start_time
        result = response.json()
        
        print(f"✓ Request successful (took {elapsed:.2f}s)")
        print(f"\nResponse:")
        print("-" * 80)
        print(result["choices"][0]["message"]["content"])
        print("-" * 80)
        print(f"Tokens: {result['usage']['prompt_tokens']} prompt + {result['usage']['completion_tokens']} completion")
        
        return True
    except requests.exceptions.RequestException as e:
        print(f"✗ Request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"  Response: {e.response.text}")
        return False


def test_local_image(image_path=None):
    """Test image understanding with a local file."""
    print("\n" + "=" * 80)
    print("Test 3: Local Image Understanding")
    print("=" * 80)
    
    # Try to find a test image
    if image_path is None:
        test_images = [
            "/home/naresh/datasets/test_image.jpg",
            "/home/naresh/datasets/test_image.png",
        ]
        
        for img in test_images:
            if os.path.exists(img):
                image_path = img
                break
    
    if image_path is None or not os.path.exists(image_path):
        print(f"⊘ Skipping: No local test image found")
        print(f"  Place a test image at: /home/naresh/datasets/test_image.jpg")
        return None
    
    print(f"Using image: {image_path}")
    
    # Encode image
    try:
        image_b64 = encode_image_to_base64(image_path)
    except Exception as e:
        print(f"✗ Failed to encode image: {e}")
        return False
    
    payload = {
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
                        "text": "What do you see in this image? Provide a detailed description."
                    }
                ]
            }
        ],
        "max_tokens": 512,
        "temperature": 0.7
    }
    
    try:
        print("Sending request...")
        start_time = time.time()
        
        response = requests.post(
            f"{API_BASE_URL}/chat/completions",
            json=payload,
            timeout=TIMEOUT
        )
        response.raise_for_status()
        
        elapsed = time.time() - start_time
        result = response.json()
        
        print(f"✓ Request successful (took {elapsed:.2f}s)")
        print(f"\nResponse:")
        print("-" * 80)
        print(result["choices"][0]["message"]["content"])
        print("-" * 80)
        
        return True
    except requests.exceptions.RequestException as e:
        print(f"✗ Request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"  Response: {e.response.text}")
        return False


def test_video_url():
    """Test video understanding with a URL."""
    print("\n" + "=" * 80)
    print("Test 4: Video Understanding")
    print("=" * 80)
    
    # Example video URL - replace with actual test video
    video_url = "http://localhost:8080/sample_video.mp4"
    
    print(f"⊘ Skipping: Video test requires local video server")
    print(f"  To test video:")
    print(f"  1. Start HTTP server: cd /home/naresh/datasets/videos && python3 -m http.server 8080")
    print(f"  2. Place a test video in: /home/naresh/datasets/videos/")
    print(f"  3. Update video_url in this script")
    
    return None


def test_text_only():
    """Test text-only interaction (no vision)."""
    print("\n" + "=" * 80)
    print("Test 5: Text-Only Interaction")
    print("=" * 80)
    
    payload = {
        "model": "qwen3-vl-235b-thinking",
        "messages": [
            {
                "role": "user",
                "content": "Explain what a vision-language model is and what it can do."
            }
        ],
        "max_tokens": 256,
        "temperature": 0.7
    }
    
    try:
        print("Sending request...")
        start_time = time.time()
        
        response = requests.post(
            f"{API_BASE_URL}/chat/completions",
            json=payload,
            timeout=TIMEOUT
        )
        response.raise_for_status()
        
        elapsed = time.time() - start_time
        result = response.json()
        
        print(f"✓ Request successful (took {elapsed:.2f}s)")
        print(f"\nResponse:")
        print("-" * 80)
        print(result["choices"][0]["message"]["content"])
        print("-" * 80)
        
        return True
    except requests.exceptions.RequestException as e:
        print(f"✗ Request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"  Response: {e.response.text}")
        return False


def main():
    """Run all tests."""
    print("Qwen3-VL-235B-A22B-Thinking Service Test Suite")
    print("=" * 80)
    print(f"API Base URL: {API_BASE_URL}")
    print(f"Timeout: {TIMEOUT}s")
    print()
    
    # Track results
    results = {}
    
    # Test 1: Health check
    if not test_health():
        print("\n" + "=" * 80)
        print("ERROR: Service is not running. Please start it first:")
        print("  cd /home/naresh/qwen3-vl-service")
        print("  ./start_service.sh")
        print("=" * 80)
        sys.exit(1)
    results["health"] = True
    
    # Wait a moment between tests
    time.sleep(2)
    
    # Test 2: Image URL
    results["image_url"] = test_image_url()
    time.sleep(2)
    
    # Test 3: Local image
    results["local_image"] = test_local_image()
    time.sleep(2)
    
    # Test 4: Video (informational only)
    results["video"] = test_video_url()
    time.sleep(2)
    
    # Test 5: Text-only
    results["text_only"] = test_text_only()
    
    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    
    for test_name, result in results.items():
        if result is True:
            status = "✓ PASS"
        elif result is False:
            status = "✗ FAIL"
        else:
            status = "⊘ SKIP"
        
        print(f"{test_name:20s}: {status}")
    
    print("=" * 80)
    
    # Exit code
    failed_tests = [name for name, result in results.items() if result is False]
    if failed_tests:
        print(f"\n{len(failed_tests)} test(s) failed")
        sys.exit(1)
    else:
        print("\nAll tests passed or skipped successfully!")
        sys.exit(0)


if __name__ == "__main__":
    main()

