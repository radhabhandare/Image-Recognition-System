import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
import tensorflow as tf
import os
import threading
import time
import sys
from utils.image_processor import ImageProcessor

app = Flask(__name__)

# Global variables for camera
camera = None
camera_active = False
current_frame = None
prediction_result = [{"class": "No object detected", "confidence": 0}]
processing_frame = False
frame_count = 0

# Get the absolute path with proper encoding
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'model', 'image_classifier_model.keras')
model_h5_path = os.path.join(base_dir, 'model', 'image_classifier_model.h5')
labels_path = os.path.join(base_dir, 'model', 'class_labels.txt')
temp_dir = os.path.join(base_dir, 'static', 'uploads')

# Create temp directory if it doesn't exist
os.makedirs(temp_dir, exist_ok=True)

print("="*50)
print("CAMERA APP STARTING...")
print("="*50)
print(f"Base directory: {base_dir}")
print(f"Temp directory: {temp_dir}")
print(f"Model path (.keras): {model_path}")
print(f"Labels path: {labels_path}")

# Check if model exists
if os.path.exists(model_path):
    print(f"✓ Model found at: {model_path}")
    model_file = model_path
elif os.path.exists(model_h5_path):
    print(f"✓ Model found at: {model_h5_path}")
    model_file = model_h5_path
else:
    print("✗ Model file not found!")
    print("Please train the model first by running: python model/train_model.py")
    model_file = None

# Initialize image processor
if model_file and os.path.exists(labels_path):
    image_processor = ImageProcessor(model_file, labels_path)
    print("✓ Image processor initialized")
else:
    print("✗ Cannot initialize image processor")
    image_processor = None

def get_camera():
    """Get or create camera instance"""
    global camera, camera_active
    try:
        if camera is None:
            print("Attempting to open camera...")
            # Try different camera indices
            for i in range(3):
                camera = cv2.VideoCapture(i)
                if camera.isOpened():
                    print(f"✓ Camera opened successfully with index {i}")
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    camera.set(cv2.CAP_PROP_FPS, 30)
                    camera_active = True
                    return camera
                else:
                    if camera:
                        camera.release()
                    camera = None
            
            print("✗ Could not open any camera")
            return None
        return camera
    except Exception as e:
        print(f"Error opening camera: {e}")
        return None

def release_camera():
    """Release camera resources"""
    global camera, camera_active
    if camera is not None:
        camera.release()
        camera = None
        camera_active = False
        print("Camera released")

def process_frame_for_prediction(frame):
    """Process a single frame for prediction"""
    global prediction_result, processing_frame, frame_count
    
    if processing_frame or image_processor is None:
        return
    
    processing_frame = True
    
    try:
        # Save frame temporarily with a unique name to avoid conflicts
        temp_path = os.path.join(temp_dir, f'temp_frame_{frame_count}.jpg')
        cv2.imwrite(temp_path, frame)
        
        # Make prediction
        predictions = image_processor.predict(temp_path)
        
        if predictions and len(predictions) > 0 and 'error' not in predictions[0]:
            prediction_result = predictions
        else:
            prediction_result = [{"class": "Detection failed", "confidence": 0}]
        
        # Clean up old temp files
        for f in os.listdir(temp_dir):
            if f.startswith('temp_frame_') and f != f'temp_frame_{frame_count}.jpg':
                try:
                    os.remove(os.path.join(temp_dir, f))
                except:
                    pass
        
    except Exception as e:
        print(f"Error processing frame: {e}")
        prediction_result = [{"class": "Error", "confidence": 0}]
    
    processing_frame = False

def draw_predictions(frame, predictions):
    """Draw prediction results on frame"""
    if predictions and len(predictions) > 0:
        # Get the top prediction
        top_pred = predictions[0]
        class_name = top_pred.get('class', 'Unknown')
        confidence = top_pred.get('confidence', 0) * 100
        
        # Draw background for text
        cv2.rectangle(frame, (10, 10), (400, 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (400, 100), (255, 255, 255), 2)
        
        # Put text
        text = f"Object: {class_name}"
        confidence_text = f"Confidence: {confidence:.1f}%"
        
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, confidence_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw a colored bar for confidence
        bar_width = int(confidence * 3)
        cv2.rectangle(frame, (20, 80), (20 + bar_width, 90), (0, 255, 0), -1)
        
        # Draw FPS
        fps_text = f"FPS: {30}"
        cv2.putText(frame, fps_text, (500, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame

def generate_frames():
    """Generator function for video streaming"""
    global camera_active, current_frame, prediction_result, frame_count
    
    cam = get_camera()
    if cam is None:
        print("No camera available")
        # Return a blank frame with error message
        while camera_active:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "No Camera Available", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(blank, "Check camera connection", (180, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            ret, buffer = cv2.imencode('.jpg', blank)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.1)
        return
    
    last_prediction_time = time.time()
    
    while camera_active:
        try:
            success, frame = cam.read()
            if not success:
                print("Failed to read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            current_frame = frame.copy()
            frame_count += 1
            
            # Process every 30th frame for prediction (to save CPU)
            current_time = time.time()
            if current_time - last_prediction_time > 0.5:  # Every 0.5 seconds
                # Run prediction in background thread
                thread = threading.Thread(target=process_frame_for_prediction, args=(frame.copy(),))
                thread.daemon = True
                thread.start()
                last_prediction_time = current_time
            
            # Draw predictions on frame
            frame_with_pred = draw_predictions(frame, prediction_result)
            
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame_with_pred)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
        except Exception as e:
            print(f"Error in generate_frames: {e}")
            break

@app.route('/')
def index():
    """Main page - render camera interface"""
    return render_template('camera.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera')
def start_camera():
    """Start the camera"""
    global camera_active
    try:
        cam = get_camera()
        if cam is not None and cam.isOpened():
            camera_active = True
            return jsonify({'success': True, 'message': 'Camera started'})
        else:
            return jsonify({'success': False, 'error': 'Could not open camera'})
    except Exception as e:
        print(f"Error starting camera: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/stop_camera')
def stop_camera():
    """Stop the camera"""
    global camera_active
    camera_active = False
    release_camera()
    return jsonify({'success': True, 'message': 'Camera stopped'})

@app.route('/capture')
def capture():
    """Capture current frame and save it"""
    global current_frame, prediction_result
    
    if current_frame is None:
        return jsonify({'success': False, 'error': 'No frame available'})
    
    try:
        # Save captured image
        timestamp = int(time.time())
        filename = f'capture_{timestamp}.jpg'
        save_path = os.path.join(temp_dir, filename)
        cv2.imwrite(save_path, current_frame)
        
        # Get prediction for captured image
        if image_processor:
            predictions = image_processor.predict(save_path)
        else:
            predictions = [{"class": "Model not loaded", "confidence": 0}]
        
        return jsonify({
            'success': True,
            'image_path': f'/static/uploads/{filename}',
            'predictions': predictions,
            'timestamp': timestamp
        })
    except Exception as e:
        print(f"Error capturing image: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/get_current_prediction')
def get_current_prediction():
    """Get the current prediction"""
    global prediction_result
    return jsonify({'predictions': prediction_result})

@app.route('/health')
def health():
    """Health check"""
    camera_available = False
    if camera is not None:
        camera_available = camera.isOpened()
    
    return jsonify({
        'status': 'healthy',
        'camera_active': camera_active,
        'camera_available': camera_available,
        'model_loaded': image_processor is not None and image_processor.model is not None,
        'temp_dir_exists': os.path.exists(temp_dir)
    })

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Starting Camera App...")
    print(f"URL: http://localhost:5001")
    print("="*50)
    print("\nInstructions:")
    print("1. Open http://localhost:5001 in your browser")
    print("2. Click 'Start Camera' and allow camera access")
    print("3. Show objects to the camera")
    print("4. The AI will identify them in real-time")
    print("\n" + "="*50)
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5001, threaded=True)
    except Exception as e:
        print(f"Error starting app: {e}")
    finally:
        release_camera()