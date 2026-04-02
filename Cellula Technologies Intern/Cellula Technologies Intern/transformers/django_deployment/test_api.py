#!/usr/bin/env python
"""
Test client for the Video Theft Classification API
Usage: python test_api.py <image_path>
"""
import requests
import sys
import json
from pathlib import Path

API_BASE_URL = 'http://localhost:8000/api'

def test_health():
    """Test health endpoint"""
    print("Testing health endpoint...")
    response = requests.get(f'{API_BASE_URL}/health/')
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_prediction(image_path):
    """Test prediction endpoint with file upload"""
    print(f"Testing prediction with image: {image_path}")
    
    if not Path(image_path).exists():
        print(f"Error: Image not found: {image_path}")
        return
    
    # File upload
    with open(image_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(f'{API_BASE_URL}/predictions/predict/', files=files)
    
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_list_predictions():
    """List all predictions"""
    print("Listing all predictions...")
    response = requests.get(f'{API_BASE_URL}/predictions/')
    print(f"Status: {response.status_code}")
    data = response.json()
    print(f"Total predictions: {data.get('count', 'N/A')}")
    if 'results' in data:
        for pred in data['results'][:3]:  # Show first 3
            print(f"  - {pred['prediction']} ({pred['confidence']:.2%}) @ {pred['created_at']}")
    print()

def main():
    try:
        # Test health
        test_health()
        
        # Test prediction if image provided
        if len(sys.argv) > 1:
            image_path = sys.argv[1]
            test_prediction(image_path)
        
        # List predictions
        test_list_predictions()
        
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to API server.")
        print("Make sure the Django server is running:")
        print("  python manage.py runserver")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    main()
