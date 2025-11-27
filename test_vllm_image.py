#!/usr/bin/env python3
"""
Image Understanding Test for vLLM 0.11.0 Service
Tests vision capabilities with image inputs
"""

import requests
import base64
import time
import sys
import os

SERVICE_URL = "http://localhost:7001"

def test_image_url():
    """Test 1: Image from URL"""
    print("\n" + "="*60)
    print("TEST 1: Image Understanding from URL")
    print("="*60)
    
    # Using a sample image URL
    image_url = "https://raw.githubusercontent.com/QwenLM/Qwen-VL/master/assets/mm_tutorial/Rebecca_(1939_poster)_Small.jpeg"
    
    try:
        start_time = time.time()
        
        response = requests.post(
            f"{SERVICE_URL}/v1/chat/completions",
            json={
                "model": "qwen3-vl-235b-thinking",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": "Describe this image in detail."}
                    ]
                }],
                "max_tokens": 512,
                "temperature": 0.7
            },
            timeout=120
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            usage = data.get('usage', {})
            
            print("✅ Image URL test successful")
            print(f"   Image URL: {image_url}")
            print(f"   Time: {elapsed_time:.2f}s")
            print(f"   Tokens: {usage.get('total_tokens', 'N/A')}")
            print(f"\n   Response:")
            print(f"   {content[:500]}...")
            return True
        else:
            print(f"❌ Image URL test failed: Status {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Image URL test failed: {e}")
        return False

def test_image_base64(image_path=None):
    """Test 2: Image from Base64"""
    print("\n" + "="*60)
    print("TEST 2: Image Understanding from Base64")
    print("="*60)
    
    # If no image path provided, skip this test
    if not image_path or not os.path.exists(image_path):
        print("⚠️  No local image provided, skipping base64 test")
        print("   To test with local image, run:")
        print("   python test_vllm_image.py /path/to/image.jpg")
        return None
    
    try:
        # Read and encode image
        with open(image_path, "rb") as f:
            image_data = f.read()
            image_b64 = base64.b64encode(image_data).decode()
        
        # Determine image type
        ext = image_path.lower().split('.')[-1]
        mime_types = {
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'png': 'image/png',
            'gif': 'image/gif',
            'webp': 'image/webp'
        }
        mime_type = mime_types.get(ext, 'image/jpeg')
        
        start_time = time.time()
        
        response = requests.post(
            f"{SERVICE_URL}/v1/chat/completions",
            json={
                "model": "qwen3-vl-235b-thinking",
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}
                        },
                        {"type": "text", "text": "What do you see in this image? Describe it in detail."}
                    ]
                }],
                "max_tokens": 512,
                "temperature": 0.7
            },
            timeout=120
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            usage = data.get('usage', {})
            
            print("✅ Base64 image test successful")
            print(f"   Image file: {image_path}")
            print(f"   Image size: {len(image_data)} bytes")
            print(f"   Time: {elapsed_time:.2f}s")
            print(f"   Tokens: {usage.get('total_tokens', 'N/A')}")
            print(f"\n   Response:")
            print(f"   {content[:500]}...")
            return True
        else:
            print(f"❌ Base64 image test failed: Status {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Base64 image test failed: {e}")
        return False

def test_multi_turn_with_image():
    """Test 3: Multi-turn conversation with image"""
    print("\n" + "="*60)
    print("TEST 3: Multi-turn Conversation with Image")
    print("="*60)
    
    image_url = "https://raw.githubusercontent.com/QwenLM/Qwen-VL/master/assets/mm_tutorial/Rebecca_(1939_poster)_Small.jpeg"
    
    try:
        # First turn: Describe image
        start_time = time.time()
        
        response1 = requests.post(
            f"{SERVICE_URL}/v1/chat/completions",
            json={
                "model": "qwen3-vl-235b-thinking",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": "What type of image is this?"}
                    ]
                }],
                "max_tokens": 100,
                "temperature": 0.7
            },
            timeout=120
        )
        
        if response1.status_code != 200:
            print(f"❌ First turn failed: Status {response1.status_code}")
            return False
        
        data1 = response1.json()
        content1 = data1['choices'][0]['message']['content']
        
        # Second turn: Follow-up question
        response2 = requests.post(
            f"{SERVICE_URL}/v1/chat/completions",
            json={
                "model": "qwen3-vl-235b-thinking",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": "What type of image is this?"}
                        ]
                    },
                    {"role": "assistant", "content": content1},
                    {"role": "user", "content": "What colors are prominent?"}
                ],
                "max_tokens": 100,
                "temperature": 0.7
            },
            timeout=120
        )
        
        elapsed_time = time.time() - start_time
        
        if response2.status_code == 200:
            data2 = response2.json()
            content2 = data2['choices'][0]['message']['content']
            
            print("✅ Multi-turn conversation successful")
            print(f"   Time: {elapsed_time:.2f}s")
            print(f"\n   Turn 1:")
            print(f"   User: What type of image is this?")
            print(f"   Assistant: {content1}")
            print(f"\n   Turn 2:")
            print(f"   User: What colors are prominent?")
            print(f"   Assistant: {content2}")
            return True
        else:
            print(f"❌ Second turn failed: Status {response2.status_code}")
            return False
    except Exception as e:
        print(f"❌ Multi-turn test failed: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("vLLM 0.11.0 Image Understanding Test Suite")
    print("="*60)
    print(f"Service URL: {SERVICE_URL}")
    print("="*60)
    
    # Get image path from command line if provided
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    
    results = []
    
    # Run tests
    results.append(("Image URL", test_image_url()))
    
    base64_result = test_image_base64(image_path)
    if base64_result is not None:
        results.append(("Base64 Image", base64_result))
    
    results.append(("Multi-turn", test_multi_turn_with_image()))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    print("="*60)
    print(f"Total: {passed}/{total} tests passed")
    print("="*60)
    
    return 0 if passed == total else 1

if __name__ == "__main__":
    sys.exit(main())

