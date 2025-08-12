import requests
import json

# API base URL
BASE_URL = 'http://localhost:5000'

def test_health():
    """Test health endpoint"""
    response = requests.get(f'{BASE_URL}/health')
    print("Health Check:")
    print(json.dumps(response.json(), indent=2))
    print("-" * 50)

def test_info():
    """Test model info endpoint"""
    response = requests.get(f'{BASE_URL}/info')
    print("Model Info:")
    print(json.dumps(response.json(), indent=2))
    print("-" * 50)

def test_prediction(image_path):
    """Test prediction endpoint with an image"""
    try:
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(f'{BASE_URL}/predict', files=files)
        
        print(f"Prediction for {image_path}:")
        print(json.dumps(response.json(), indent=2))
        print("-" * 50)
        
    except FileNotFoundError:
        print(f"Image file {image_path} not found")
    except Exception as e:
        print(f"Error testing prediction: {e}")

def test_batch_prediction(image_paths):
    """Test batch prediction endpoint"""
    try:
        files = []
        for path in image_paths:
            files.append(('files', open(path, 'rb')))
        
        response = requests.post(f'{BASE_URL}/predict_batch', files=files)
        
        # Close file handles
        for _, file_handle in files:
            file_handle.close()
        
        print("Batch Prediction:")
        print(json.dumps(response.json(), indent=2))
        print("-" * 50)
        
    except Exception as e:
        print(f"Error testing batch prediction: {e}")

if __name__ == "__main__":
    print("Testing Brain Tumor Classification API")
    print("=" * 50)
    
    # Test basic endpoints
    test_health()
    test_info()
    
    # Test prediction with a sample image
    # Replace with actual image path
    sample_image = "sample_brain_scan.jpg"
    test_prediction(sample_image)
    
    # Test batch prediction
    # Replace with actual image paths
    sample_images = ["sample1.jpg", "sample2.jpg"]
    test_batch_prediction(sample_images)