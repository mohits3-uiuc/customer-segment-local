"""
Test script for Customer Segmentation API
Demonstrates how to call the API endpoints
"""

import requests
import json

# API base URL
BASE_URL = "http://localhost:5000"

def test_health_check():
    """Test the health check endpoint"""
    print("=" * 80)
    print("TEST 1: Health Check")
    print("=" * 80)
    
    response = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {response.status_code}")
    print(f"Response:\n{json.dumps(response.json(), indent=2)}\n")

def test_single_prediction():
    """Test single customer prediction"""
    print("=" * 80)
    print("TEST 2: Single Customer Prediction")
    print("=" * 80)
    
    # Health-focused customer
    customer_data = {
        "customer_id": "TEST-001",
        "grocery_spending": 450,
        "entertainment_spending": 100,
        "travel_spending": 150,
        "education_spending": 50,
        "health_spending": 600,
        "pet_spending": 50,
        "transaction_frequency": 28
    }
    
    print(f"Request Data:\n{json.dumps(customer_data, indent=2)}\n")
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=customer_data,
        headers={'Content-Type': 'application/json'}
    )
    
    print(f"Status Code: {response.status_code}")
    print(f"Response:\n{json.dumps(response.json(), indent=2)}\n")

def test_batch_prediction():
    """Test batch customer prediction"""
    print("=" * 80)
    print("TEST 3: Batch Customer Prediction")
    print("=" * 80)
    
    batch_data = {
        "customers": [
            {
                "customer_id": "BATCH-001",
                "grocery_spending": 450,
                "entertainment_spending": 100,
                "travel_spending": 150,
                "education_spending": 50,
                "health_spending": 600,
                "pet_spending": 50
            },
            {
                "customer_id": "BATCH-002",
                "grocery_spending": 200,
                "entertainment_spending": 400,
                "travel_spending": 900,
                "education_spending": 50,
                "health_spending": 150,
                "pet_spending": 50
            },
            {
                "customer_id": "BATCH-003",
                "grocery_spending": 300,
                "entertainment_spending": 200,
                "travel_spending": 100,
                "education_spending": 50,
                "health_spending": 200,
                "pet_spending": 650
            }
        ]
    }
    
    print(f"Request: {len(batch_data['customers'])} customers\n")
    
    response = requests.post(
        f"{BASE_URL}/batch_predict",
        json=batch_data,
        headers={'Content-Type': 'application/json'}
    )
    
    print(f"Status Code: {response.status_code}")
    print(f"Response:\n{json.dumps(response.json(), indent=2)}\n")

def test_get_clusters():
    """Test get clusters endpoint"""
    print("=" * 80)
    print("TEST 4: Get All Clusters")
    print("=" * 80)
    
    response = requests.get(f"{BASE_URL}/clusters")
    print(f"Status Code: {response.status_code}")
    print(f"Response:\n{json.dumps(response.json(), indent=2)}\n")

def test_model_info():
    """Test model info endpoint"""
    print("=" * 80)
    print("TEST 5: Get Model Information")
    print("=" * 80)
    
    response = requests.get(f"{BASE_URL}/model_info")
    print(f"Status Code: {response.status_code}")
    print(f"Response:\n{json.dumps(response.json(), indent=2)}\n")

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("🧪 CUSTOMER SEGMENTATION API - TEST SUITE")
    print("=" * 80)
    print(f"\n💡 Make sure the API is running at {BASE_URL}")
    print("   Run: python app.py")
    print("\n" + "=" * 80 + "\n")
    
    try:
        # Run all tests
        test_health_check()
        test_single_prediction()
        test_batch_prediction()
        test_get_clusters()
        test_model_info()
        
        print("=" * 80)
        print("✅ ALL TESTS COMPLETED")
        print("=" * 80)
        
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Could not connect to API")
        print("   Please make sure the API is running:")
        print("   python app.py")
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
