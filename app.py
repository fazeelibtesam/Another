from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
from ModelPredictor import BrainTumorPredictor
import traceback

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize the predictor
try:
    # Try different possible model file names/paths
    model_paths = [
        'final_custom_model.keras',
        'final_custom_model.h5',
        './final_custom_model.keras',
        './final_custom_model.h5'
    ]
    
    predictor = None
    for path in model_paths:
        try:
            if os.path.exists(path):
                predictor = BrainTumorPredictor(path)
                print(f"Model loaded successfully from: {path}")
                break
        except Exception as e:
            print(f"Failed to load model from {path}: {e}")
            continue
    
    if predictor is None:
        print("No model file found. Please ensure your model file is in the current directory.")
        print("Looking for: final_custom_model.keras or final_custom_model.h5")
        
except Exception as e:
    print(f"Error initializing predictor: {e}")
    predictor = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': 'Brain Tumor Classification API',
        'version': '1.0',
        'endpoints': {
            'predict': '/predict (POST)',
            'health': '/health (GET)',
            'info': '/info (GET)'
        }
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor is not None
    })

@app.route('/info', methods=['GET'])
def model_info():
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_type': 'Custom CNN',
        'input_size': predictor.img_size,
        'classes': predictor.class_names,
        'num_classes': len(predictor.class_names)
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if model is loaded
        if predictor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file type
        if not allowed_file(file.filename):
            return jsonify({
                'error': 'Invalid file type. Allowed types: ' + ', '.join(ALLOWED_EXTENSIONS)
            }), 400
        
        # Read file data
        file_data = file.read()
        
        # Make prediction
        result = predictor.predict(file_data)
        
        return jsonify({
            'success': True,
            'prediction': result
        })
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        print(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    try:
        # Check if model is loaded
        if predictor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Check if files are present
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        
        if not files or all(file.filename == '' for file in files):
            return jsonify({'error': 'No files selected'}), 400
        
        results = []
        for i, file in enumerate(files):
            try:
                if file and allowed_file(file.filename):
                    file_data = file.read()
                    result = predictor.predict(file_data)
                    results.append({
                        'file_index': i,
                        'filename': secure_filename(file.filename),
                        'prediction': result
                    })
                else:
                    results.append({
                        'file_index': i,
                        'filename': file.filename,
                        'error': 'Invalid file type'
                    })
            except Exception as e:
                results.append({
                    'file_index': i,
                    'filename': file.filename,
                    'error': str(e)
                })
        
        return jsonify({
            'success': True,
            'results': results
        })
        
    except Exception as e:
        print(f"Error in batch prediction: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16MB'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
