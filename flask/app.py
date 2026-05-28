from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image
import os
import torch
import torch.nn as nn
from torchvision import transforms, models
import json
from gradcam import generate_gradcam_for_image

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

try:
    with open('models/model_config.json', 'r') as f:
        model_config = json.load(f)
except:
    model_config = {
        'num_classes': 4,
        'class_names': ['glioma', 'meningioma', 'notumor', 'pituitary'],
        'class_names_pl': ['Glejak (Glioma)', 'Oponiak (Meningioma)', 'Brak guza (No Tumor)', 'Guz przysadki (Pituitary)'],
        'image_size': 224
    }

CLASS_NAMES = {i: name for i, name in enumerate(model_config['class_names_pl'])}

model = models.resnet50(weights=None)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, model_config['num_classes'])

model_path = 'models/finetuning.pth'
try:
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"Model loaded: {model_path}")
except Exception as e:
    print(f"Model load error: {e}")
    model = None

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(image_path):
    if model is None:
        return {
            'class_id': 0,
            'class_name': CLASS_NAMES[0],
            'confidence': 0.0,
            'all_probabilities': {},
            'error': 'Model nie zostal zaladowany'
        }

    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            predicted_class = predicted.item()
            confidence_pct = confidence.item() * 100

            all_probs = {
                CLASS_NAMES[i]: float(probabilities[0][i].item() * 100)
                for i in range(len(CLASS_NAMES))
            }

        return {
            'class_id': predicted_class,
            'class_name': CLASS_NAMES[predicted_class],
            'confidence': round(confidence_pct, 2),
            'all_probabilities': all_probs
        }

    except Exception as e:
        print(f"Prediction error: {e}")
        return {
            'class_id': 0,
            'class_name': CLASS_NAMES[0],
            'confidence': 0.0,
            'all_probabilities': {},
            'error': str(e)
        }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(request.url)

    file = request.files['file']

    if file.filename == '':
        return redirect(request.url)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        img = Image.open(filepath)
        img_size = img.size

        prediction = predict_image(filepath)

        gradcam_filename = None
        if model is not None and 'error' not in prediction:
            try:
                gradcam_img = generate_gradcam_for_image(
                    model,
                    filepath,
                    prediction['class_id'],
                    device=device
                )
                gradcam_filename = f"gradcam_{filename}"
                gradcam_path = os.path.join(app.config['UPLOAD_FOLDER'], gradcam_filename)
                gradcam_img.save(gradcam_path)
            except Exception as e:
                print(f"GradCAM error: {e}")
                gradcam_filename = None

        prediction_result = {
            'class_id': prediction['class_id'],
            'class_name': prediction['class_name'],
            'confidence': prediction['confidence'],
            'all_probabilities': prediction['all_probabilities'],
            'image_path': f'uploads/{filename}',
            'gradcam_path': f'uploads/{gradcam_filename}' if gradcam_filename else None,
            'image_size': img_size,
            'model_loaded': model is not None
        }

        if 'error' in prediction:
            prediction_result['error'] = prediction['error']

        return render_template('result.html', result=prediction_result)

    return redirect(url_for('index'))


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
