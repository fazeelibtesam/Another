import numpy as np
import tensorflow as tf
from PIL import Image
import io

def img_to_array(img):
    """Simple replacement for img_to_array"""
    return np.array(img)

class BrainTumorPredictor:
    def __init__(self, model_path='final_custom_model.keras'):
        """
        Initialize the predictor with the trained model
        """
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.img_size = (224, 224)
        self.class_names = ["Meningioma", "Glioma", "Pituitary"]
    
    def preprocess_image(self, image_data):
        """
        Preprocess image data for prediction
        Args:
            image_data: Image file data (bytes) or PIL Image
        Returns:
            Preprocessed numpy array
        """
        try:
            # Handle different input types
            if isinstance(image_data, bytes):
                image = Image.open(io.BytesIO(image_data))
            elif isinstance(image_data, str):
                image = Image.open(image_data)
            else:
                image = image_data
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize image
            image = image.resize(self.img_size)
            
            # Convert to array and normalize
            image_array = img_to_array(image) / 255.0
            
            # Add batch dimension
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            raise ValueError(f"Error preprocessing image: {str(e)}")
    
    def predict(self, image_data):
        """
        Make prediction on image
        Args:
            image_data: Image file data
        Returns:
            Dictionary with prediction results
        """
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_data)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get predicted class and confidence
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            predicted_class = self.class_names[predicted_class_idx]
            
            # Get all class probabilities
            class_probabilities = {
                self.class_names[i]: float(predictions[0][i]) 
                for i in range(len(self.class_names))
            }
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'class_probabilities': class_probabilities
            }
            
        except Exception as e:
            raise Exception(f"Error making prediction: {str(e)}")
    
    def predict_batch(self, image_list):
        """
        Make predictions on multiple images
        Args:
            image_list: List of image data
        Returns:
            List of prediction dictionaries
        """
        results = []
        for image_data in image_list:
            try:
                result = self.predict(image_data)
                results.append(result)
            except Exception as e:
                results.append({'error': str(e)})
        
        return results

# For standalone testing
if __name__ == "__main__":
    # Test the predictor
    try:
        predictor = BrainTumorPredictor()
        print("Model loaded successfully!")
        print(f"Model expects input shape: {predictor.img_size}")
        print(f"Classes: {predictor.class_names}")
    except Exception as e:
        print(f"Error loading model: {e}")