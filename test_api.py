import requests
import json

BASE_URL = "http://localhost:8000"

def test_all_endpoints():
    print("🚀 Testing SentimentX API...\n")
    
    # Test 1: Root endpoint
    print("1. Testing root endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"   Status: {response.status_code}")
        print(f"   Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"   Failed: {e}")
    
    print("\n" + "="*50 + "\n")
    
    # Test 2: Health endpoint
    print("2. Testing health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"   Status: {response.status_code}")
        print(f"   Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"   Failed: {e}")
    
    print("\n" + "="*50 + "\n")
    
    # Test 3: Predictions
    print("3. Testing prediction endpoint...")
    test_texts = [
        "I absolutely love this movie! Fantastic acting and great story!",
        "This is the worst film ever made. Terrible and boring.",
        "It's okay, nothing special but watchable.",
        "The cinematography was beautiful but the plot was weak.",
        "Amazing performance by all actors, highly recommended!"
    ]
    
    for i, text in enumerate(test_texts, 1):
        try:
            print(f"   Sample {i}: '{text[:40]}...'")
            response = requests.post(
                f"{BASE_URL}/predict",
                json={"text": text},
                timeout=10
            )
            if response.status_code == 200:
                result = response.json()
                pred = result['predicted_label']
                confidence = max(result['scores'].values())
                print(f"      Prediction: {pred} (confidence: {confidence:.3f})")
            else:
                print(f"      Failed: Status {response.status_code}")
        except Exception as e:
            print(f"      Error: {e}")
    
    print("\n" + "="*50 + "\n")
    
    # Test 4: Explanation
    print("4. Testing explanation endpoint...")
    try:
        response = requests.post(
            f"{BASE_URL}/explain",
            json={"text": "I love the acting but the story could be better"},
            timeout=10
        )
        if response.status_code == 200:
            result = response.json()
            print(f"   Status: {response.status_code}")
            print(f"   Explanation available: {len(result.get('explanation', []))} features")
        else:
            print(f"   Failed: Status {response.status_code} - {response.json()}")
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\n" + "="*50)
    print("🎉 Testing completed!")

if __name__ == "__main__":
    test_all_endpoints()
