#!/usr/bin/env python3
"""
Basic Test Suite for vLLM 0.11.0 Service
Tests health check, model listing, and text-only inference
"""

import requests
import time
import sys

SERVICE_URL = "http://localhost:7001"

def test_health_check():
    """Test 1: Health Check"""
    print("\n" + "="*60)
    print("TEST 1: Health Check")
    print("="*60)
    try:
        response = requests.get(f"{SERVICE_URL}/health", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("✅ Health check passed")
            print(f"   Status: {data.get('status')}")
            print(f"   Model loaded: {data.get('model_loaded')}")
            if 'gpu_memory' in data:
                print(f"   GPU memory: {data['gpu_memory']}")
            return True
        else:
            print(f"❌ Health check failed: Status {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_list_models():
    """Test 2: List Models"""
    print("\n" + "="*60)
    print("TEST 2: List Models")
    print("="*60)
    try:
        response = requests.get(f"{SERVICE_URL}/v1/models", timeout=10)
        if response.status_code == 200:
            data = response.json()
            models = data.get('data', [])
            print(f"✅ Models listed successfully")
            print(f"   Found {len(models)} model(s):")
            for model in models:
                print(f"   - {model['id']}")
            return True
        else:
            print(f"❌ List models failed: Status {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ List models failed: {e}")
        return False

def test_text_inference():
    """Test 3: Text-Only Inference"""
    print("\n" + "="*60)
    print("TEST 3: Text-Only Inference")
    print("="*60)
    try:
        start_time = time.time()
        
        response = requests.post(
            f"{SERVICE_URL}/v1/chat/completions",
            json={
                "model": "qwen3-vl-235b-thinking",
                "messages": [
                    {"role": "user", "content": "What is 2+2? Answer briefly."}
                ],
                "max_tokens": 50,
                "temperature": 0.7
            },
            timeout=60
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            usage = data.get('usage', {})
            
            print("✅ Text inference successful")
            print(f"   Response: {content}")
            print(f"   Time: {elapsed_time:.2f}s")
            print(f"   Tokens: {usage.get('total_tokens', 'N/A')}")
            print(f"   Prompt tokens: {usage.get('prompt_tokens', 'N/A')}")
            print(f"   Completion tokens: {usage.get('completion_tokens', 'N/A')}")
            return True
        else:
            print(f"❌ Text inference failed: Status {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Text inference failed: {e}")
        return False

def test_longer_text():
    """Test 4: Longer Text Generation"""
    print("\n" + "="*60)
    print("TEST 4: Longer Text Generation")
    print("="*60)
    try:
        start_time = time.time()
        
        response = requests.post(
            f"{SERVICE_URL}/v1/chat/completions",
            json={
                "model": "qwen3-vl-235b-thinking",
                "messages": [
                    {"role": "user", "content": "Explain the concept of mixture of experts in 2-3 sentences."}
                ],
                "max_tokens": 200,
                "temperature": 0.7
            },
            timeout=120
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            usage = data.get('usage', {})
            
            tokens_per_second = usage.get('completion_tokens', 0) / elapsed_time if elapsed_time > 0 else 0
            
            print("✅ Longer text generation successful")
            print(f"   Response length: {len(content)} chars")
            print(f"   Time: {elapsed_time:.2f}s")
            print(f"   Tokens: {usage.get('total_tokens', 'N/A')}")
            print(f"   Throughput: {tokens_per_second:.2f} tokens/sec")
            print(f"\n   Response:")
            print(f"   {content}")
            return True
        else:
            print(f"❌ Longer text generation failed: Status {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Longer text generation failed: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("vLLM 0.11.0 Basic Test Suite")
    print("="*60)
    print(f"Service URL: {SERVICE_URL}")
    print("="*60)
    
    results = []
    
    # Run tests
    results.append(("Health Check", test_health_check()))
    results.append(("List Models", test_list_models()))
    results.append(("Text Inference", test_text_inference()))
    results.append(("Longer Text", test_longer_text()))
    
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

