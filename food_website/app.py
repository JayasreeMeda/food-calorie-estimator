import os, json, io, base64
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template
from PIL import Image

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.efficientnet import preprocess_input

# ── Load model & metadata ──────────────────────────────────────────────────
BASE   = Path(__file__).resolve().parent.parent
MODEL  = keras.models.load_model(str(BASE / 'food_calorie_savedmodel.keras'))
META   = json.loads((BASE / 'food_calorie_metadata.json').read_text())

CLASS_MAP    = {int(k): v for k, v in META['class_map'].items()}
CALORIE_MAP  = META['calorie_map']
NUTRITION_MAP= META['nutrition_map']
IMG_SIZE     = META['img_size']

# Emoji map for food classes
EMOJI_MAP = {
    'apple_pie':'🥧','baby_back_ribs':'🍖','caesar_salad':'🥗',
    'cheesecake':'🍰','chicken_curry':'🍛','chicken_wings':'🍗',
    'chocolate_cake':'🎂','donuts':'🍩','eggs_benedict':'🍳',
    'french_fries':'🍟','fried_rice':'🍚','hamburger':'🍔',
    'hot_dog':'🌭','ice_cream':'🍦','lasagna':'🫕',
    'nachos':'🧀','omelette':'🍳','pad_thai':'🍜',
    'pancakes':'🥞','pizza':'🍕','ramen':'🍜',
    'samosa':'🥟','sushi':'🍣','tacos':'🌮','waffles':'🧇',
}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB

def predict(img_bytes, top_k=3):
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    arr = preprocess_input(np.array(img, dtype=np.float32))
    preds = MODEL.predict(np.expand_dims(arr, 0), verbose=0)[0]
    top_idx = preds.argsort()[-top_k:][::-1]
    results = []
    for i in top_idx:
        cls  = CLASS_MAP[i]
        name = cls.replace('_', ' ').title()
        cal  = CALORIE_MAP.get(cls, 0)
        nutr = NUTRITION_MAP.get(cls, {})
        results.append({
            'class':      cls,
            'name':       name,
            'emoji':      EMOJI_MAP.get(cls, '🍽️'),
            'confidence': round(float(preds[i]) * 100, 1),
            'calories':   cal,
            'protein':    nutr.get('protein', 0),
            'fat':        nutr.get('fat', 0),
            'carbs':      nutr.get('carbs', 0),
        })
    return results

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_route():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    f = request.files['file']
    if not f.filename:
        return jsonify({'error': 'Empty filename'}), 400
    try:
        img_bytes = f.read()
        results   = predict(img_bytes)
        # Return base64 preview of the uploaded image
        b64 = base64.b64encode(img_bytes).decode()
        ext = f.filename.rsplit('.', 1)[-1].lower()
        mime = 'jpeg' if ext in ('jpg','jpeg') else ext
        return jsonify({'results': results, 'image': f'data:image/{mime};base64,{b64}'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print('\n  Food Calorie Estimator running at http://127.0.0.1:8080\n')
    app.run(debug=False, host='0.0.0.0', port=8080)
