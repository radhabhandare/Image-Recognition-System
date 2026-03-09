import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
import os

class ImageProcessor:
    def __init__(self, model_path, labels_path, img_size=(224, 224)):
        self.img_size = img_size
        self.model = self.load_model(model_path)
        self.labels = self.load_labels(labels_path)
        
    def load_model(self, model_path):
        """Load trained model"""
        try:
            # Try loading with .keras extension first
            if os.path.exists(model_path):
                model = tf.keras.models.load_model(model_path)
                print(f"Model loaded from {model_path}")
                return model
            else:
                # Try .h5 extension as fallback
                h5_path = model_path.replace('.keras', '.h5')
                if os.path.exists(h5_path):
                    model = tf.keras.models.load_model(h5_path)
                    print(f"Model loaded from {h5_path}")
                    return model
                else:
                    print(f"Model file not found at {model_path} or {h5_path}")
                    return None
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    
    def load_labels(self, labels_path):
        """Load class labels"""
        try:
            if os.path.exists(labels_path):
                with open(labels_path, 'r') as f:
                    labels = [line.strip() for line in f.readlines()]
                print(f"Labels loaded: {labels}")
                return labels
            else:
                print(f"Labels file not found at {labels_path}")
                return []
        except Exception as e:
            print(f"Error loading labels: {e}")
            return []
    
    def preprocess_image(self, image_path):
        """Preprocess image for prediction"""
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                # Try with PIL if OpenCV fails
                img = Image.open(image_path)
                img = np.array(img)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            # Resize image
            img = cv2.resize(img, self.img_size)
            
            # Convert to RGB (from BGR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Normalize
            img = img.astype(np.float32) / 255.0
            
            # Add batch dimension
            img = np.expand_dims(img, axis=0)
            
            return img
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def predict(self, image_path):
        """Make prediction on image"""
        if self.model is None:
            return [{"error": "Model not loaded properly"}]
        
        if not self.labels:
            return [{"error": "Labels not loaded properly"}]
        
        try:
            # Preprocess image
            processed_img = self.preprocess_image(image_path)
            if processed_img is None:
                return [{"error": "Failed to preprocess image"}]
            
            # Make prediction
            predictions = self.model.predict(processed_img, verbose=0)[0]
            
            # Get top 3 predictions
            top_3_idx = np.argsort(predictions)[-3:][::-1]
            
            results = []
            for idx in top_3_idx:
                if idx < len(self.labels):  # Safety check
                    results.append({
                        'class': self.labels[idx],
                        'confidence': float(predictions[idx])
                    })
            
            return results
        except Exception as e:
            print(f"Error during prediction: {e}")
            return [{"error": f"Prediction failed: {str(e)}"}]
    
    def get_object_features(self, image_path):
        """Extract additional features from image (optional)"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return {}
            
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Get image dimensions
            height, width = img.shape[:2]
            
            # Calculate average brightness
            avg_brightness = np.mean(gray)
            
            # Detect edges (as a measure of complexity)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (height * width)
            
            features = {
                'dimensions': f"{width}x{height}",
                'brightness': round(float(avg_brightness), 2),
                'edge_density': round(float(edge_density), 4)
            }
            
            return features
        except Exception as e:
            print(f"Error extracting features: {e}")
            return {}