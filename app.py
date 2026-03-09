from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
import datetime
from utils.image_processor import ImageProcessor

app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Get the absolute path
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'model', 'image_classifier_model.keras')
labels_path = os.path.join(base_dir, 'model', 'class_labels.txt')

# Initialize image processor
image_processor = ImageProcessor(model_path, labels_path)

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/camera')
def camera():
    """Render camera page - using the existing camera.html template"""
    return render_template('camera.html')  # Changed from camera_redirect.html to camera.html

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    
    try:
        # Secure filename and save
        filename = secure_filename(file.filename)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_")
        filename = timestamp + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        predictions = image_processor.predict(filepath)
        
        # Get additional features
        features = image_processor.get_object_features(filepath)
        
        # Prepare response
        response = {
            'success': True,
            'filename': filename,
            'filepath': f'/static/uploads/{filename}',
            'predictions': predictions,
            'features': features,
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': image_processor.model is not None,
        'labels_loaded': len(image_processor.labels) > 0
    })

if __name__ == '__main__':
    # Create upload folder if it doesn't exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"WARNING: Model file not found at {model_path}")
        print("Please train the model first by running: python model/train_model.py")
    
    app.run(debug=True, host='0.0.0.0', port=5000)