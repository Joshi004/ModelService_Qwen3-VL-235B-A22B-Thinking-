#!/usr/bin/env python3
"""
Performance Benchmark Test for vLLM 0.11.0 Service
Tests throughput, latency, and concurrent request handling
"""

import requests
import time
import sys
import threading
import statistics

SERVICE_URL = "http://localhost:7001"

def single_request_benchmark(num_requests=10):
    """Test 1: Single Request Latency Benchmark"""
    print("\n" + "="*60)
    print("TEST 1: Single Request Latency Benchmark")
    print("="*60)
    print(f"Running {num_requests} sequential requests...")
    
    latencies = []
    tokens_per_second = []
    
    try:
        for i in range(num_requests):
            start_time = time.time()
            
            response = requests.post(
                f"{SERVICE_URL}/v1/chat/completions",
                json={
                    "model": "qwen3-vl-235b-thinking",
                    "messages": [
                        {"role": "user", "content": "Count from 1 to 10."}
                    ],
                    "max_tokens": 100,
                    "temperature": 0.7
                },
                timeout=60
            )
            
            elapsed_time = time.time() - start_time
            latencies.append(elapsed_time)
            
            if response.status_code == 200:
                data = response.json()
                usage = data.get('usage', {})
                completion_tokens = usage.get('completion_tokens', 0)
                if completion_tokens > 0 and elapsed_time > 0:
                    tps = completion_tokens / elapsed_time
                    tokens_per_second.append(tps)
                
                print(f"  Request {i+1}/{num_requests}: {elapsed_time:.2f}s, {tps:.2f} tokens/sec")
            else:
                print(f"  Request {i+1}/{num_requests}: FAILED (Status {response.status_code})")
        
        # Calculate statistics
        avg_latency = statistics.mean(latencies)
        median_latency = statistics.median(latencies)
        min_latency = min(latencies)
        max_latency = max(latencies)
        
        if tokens_per_second:
            avg_tps = statistics.mean(tokens_per_second)
        else:
            avg_tps = 0
        
        print("\n✅ Single request benchmark completed")
        print(f"   Average latency: {avg_latency:.2f}s")
        print(f"   Median latency: {median_latency:.2f}s")
        print(f"   Min latency: {min_latency:.2f}s")
        print(f"   Max latency: {max_latency:.2f}s")
        print(f"   Average throughput: {avg_tps:.2f} tokens/sec")
        
        return True
    except Exception as e:
        print(f"❌ Single request benchmark failed: {e}")
        return False

def concurrent_request_test(num_concurrent=4, num_requests_per_thread=3):
    """Test 2: Concurrent Request Handling"""
    print("\n" + "="*60)
    print("TEST 2: Concurrent Request Handling")
    print("="*60)
    print(f"Running {num_concurrent} concurrent threads...")
    print(f"Each thread will make {num_requests_per_thread} requests")
    
    results = []
    lock = threading.Lock()
    
    def worker(thread_id):
        thread_results = []
        for i in range(num_requests_per_thread):
            start_time = time.time()
            
            try:
                response = requests.post(
                    f"{SERVICE_URL}/v1/chat/completions",
                    json={
                        "model": "qwen3-vl-235b-thinking",
                        "messages": [
                            {"role": "user", "content": f"What is {thread_id} multiplied by {i+1}?"}
                        ],
                        "max_tokens": 50,
                        "temperature": 0.7
                    },
                    timeout=120
                )
                
                elapsed_time = time.time() - start_time
                
                success = response.status_code == 200
                thread_results.append({
                    'thread_id': thread_id,
                    'request_num': i + 1,
                    'success': success,
                    'latency': elapsed_time,
                    'status_code': response.status_code
                })
                
                with lock:
                    status = "✓" if success else "✗"
                    print(f"  [{status}] Thread {thread_id}, Request {i+1}: {elapsed_time:.2f}s")
                
            except Exception as e:
                thread_results.append({
                    'thread_id': thread_id,
                    'request_num': i + 1,
                    'success': False,
                    'latency': None,
                    'error': str(e)
                })
                with lock:
                    print(f"  [✗] Thread {thread_id}, Request {i+1}: ERROR - {e}")
        
        with lock:
            results.extend(thread_results)
    
    # Start all threads
    start_time = time.time()
    threads = []
    for i in range(num_concurrent):
        thread = threading.Thread(target=worker, args=(i+1,))
        threads.append(thread)
        thread.start()
    
    # Wait for all threads to complete
    for thread in threads:
        thread.join()
    
    total_time = time.time() - start_time
    
    # Calculate statistics
    successful = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]
    
    print("\n✅ Concurrent request test completed")
    print(f"   Total time: {total_time:.2f}s")
    print(f"   Total requests: {len(results)}")
    print(f"   Successful: {len(successful)}")
    print(f"   Failed: {len(failed)}")
    
    if successful:
        latencies = [r['latency'] for r in successful]
        avg_latency = statistics.mean(latencies)
        max_latency = max(latencies)
        print(f"   Average latency: {avg_latency:.2f}s")
        print(f"   Max latency: {max_latency:.2f}s")
        print(f"   Requests/second: {len(successful) / total_time:.2f}")
    
    return len(failed) == 0

def throughput_test(duration_seconds=30):
    """Test 3: Maximum Throughput Test"""
    print("\n" + "="*60)
    print("TEST 3: Maximum Throughput Test")
    print("="*60)
    print(f"Sending requests continuously for {duration_seconds} seconds...")
    
    request_count = 0
    success_count = 0
    error_count = 0
    total_tokens = 0
    
    start_time = time.time()
    end_time = start_time + duration_seconds
    
    try:
        while time.time() < end_time:
            try:
                response = requests.post(
                    f"{SERVICE_URL}/v1/chat/completions",
                    json={
                        "model": "qwen3-vl-235b-thinking",
                        "messages": [
                            {"role": "user", "content": "Say hello."}
                        ],
                        "max_tokens": 20,
                        "temperature": 0.7
                    },
                    timeout=10
                )
                
                request_count += 1
                
                if response.status_code == 200:
                    success_count += 1
                    data = response.json()
                    usage = data.get('usage', {})
                    total_tokens += usage.get('completion_tokens', 0)
                else:
                    error_count += 1
                
                if request_count % 10 == 0:
                    elapsed = time.time() - start_time
                    print(f"  {request_count} requests in {elapsed:.1f}s ({request_count/elapsed:.2f} req/s)")
                
            except Exception as e:
                error_count += 1
                request_count += 1
        
        total_time = time.time() - start_time
        
        print("\n✅ Throughput test completed")
        print(f"   Duration: {total_time:.2f}s")
        print(f"   Total requests: {request_count}")
        print(f"   Successful: {success_count}")
        print(f"   Failed: {error_count}")
        print(f"   Requests/second: {request_count / total_time:.2f}")
        print(f"   Success rate: {100 * success_count / request_count:.1f}%")
        if total_tokens > 0:
            print(f"   Total tokens generated: {total_tokens}")
            print(f"   Tokens/second: {total_tokens / total_time:.2f}")
        
        return True
    except Exception as e:
        print(f"❌ Throughput test failed: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("vLLM 0.11.0 Performance Benchmark Suite")
    print("="*60)
    print(f"Service URL: {SERVICE_URL}")
    print("="*60)
    
    results = []
    
    # Run tests
    print("\n⚠️  Note: Performance tests will take several minutes to complete...")
    
    results.append(("Single Request Latency", single_request_benchmark(10)))
    results.append(("Concurrent Requests (4 threads)", concurrent_request_test(4, 3)))
    
    # Optional: Throughput test (comment out if too time-consuming)
    # results.append(("Throughput Test (30s)", throughput_test(30)))
    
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
    
    print("\n💡 Performance Comparison Tips:")
    print("   - Run the same tests on your transformer service")
    print("   - Compare latency and throughput numbers")
    print("   - Expected: 3-5x faster with vLLM 0.11.0")
    print("   - Monitor GPU memory: watch -n 1 nvidia-smi")
    
    return 0 if passed == total else 1

if __name__ == "__main__":
    sys.exit(main())

