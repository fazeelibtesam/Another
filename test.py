import requests
import json
import os

def test_with_image(image_path):
    """Test prediction with a specific image"""
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    print(f"Testing prediction with: {image_path}")
    
    try:
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post('http://localhost:5000/predict', files=files)
        
        if response.status_code == 200:
            result = response.json()
            if result.get('success'):
                pred = result['prediction']
                print(f"Prediction: {pred['predicted_class']}")
                print(f"Confidence: {pred['confidence']:.4f}")
                print("All probabilities:")
                for class_name, prob in pred['class_probabilities'].items():
                    print(f"   {class_name}: {prob:.4f}")
            else:
                print(f"Prediction failed: {result.get('error')}")
        else:
            print(f"HTTP Error {response.status_code}: {response.text}")
    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    print("Brain Tumor Classification Test")
    print("=" * 40)
    
    # Replace with your actual image path
    image_path = input("Enter path to your image file: ").strip()
    test_with_image(image_path)