# 🍽️ FoodLens — Food Calorie Estimation Using Deep Learning

A food image classification and calorie estimation system built with **EfficientNetB0** and deployed as a **Flask web application**. Upload a food photo and get instant calorie counts, macronutrient breakdowns, and top-3 predictions.

<br>

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Top-1 Accuracy | **86.14%** |
| Top-3 Accuracy | **95.74%** |
| Food Classes | **25** |
| Training Images | **10,625** |

<br>

## 🍕 Supported Food Classes

| | | | | |
|---|---|---|---|---|
| Apple Pie | Baby Back Ribs | Caesar Salad | Cheesecake | Chicken Curry |
| Chicken Wings | Chocolate Cake | Donuts | Eggs Benedict | French Fries |
| Fried Rice | Hamburger | Hot Dog | Ice Cream | Lasagna |
| Nachos | Omelette | Pad Thai | Pancakes | Pizza |
| Ramen | Samosa | Sushi | Tacos | Waffles |

<br>

## 🗂️ Project Structure

```
FoodLens/
├── food_website/
│   ├── app.py                          # Flask web server
│   └── templates/
│       └── index.html                  # Frontend UI
├── food_calorie_savedmodel.keras       # Trained model (download separately)
├── food_calorie_metadata.json          # Class map, calories & nutrition data
├── train_food_model.py                 # Standalone training script
├── food_calorie_estimation_v2.ipynb    # Jupyter training notebook
└── report.md                           # Full technical report
```

<br>

## ⚙️ Requirements

- Python 3.11+
- Conda (recommended) or pip

**Dependencies:**
```
tensorflow==2.21.0
flask==3.1.3
pillow==12.0.0
numpy==2.3.4
```

<br>

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-username/FoodLens.git
cd FoodLens
```

### 2. Create and activate the environment

```bash
conda create -n foodlens python=3.11
conda activate foodlens
pip install tensorflow flask pillow numpy
```

### 3. Download the trained model

The model file (`food_calorie_savedmodel.keras`) is not included in the repo due to size.
Download it and place it in the project root:

> 📥 **[Download food_calorie_savedmodel.keras](#)** ← *(add your Google Drive / HuggingFace link here)*

Your folder should look like:
```
FoodLens/
├── food_calorie_savedmodel.keras   ← place here
├── food_calorie_metadata.json
└── food_website/
```

### 4. Run the web app

```bash
python food_website/app.py
```

Then open your browser and go to:

```
http://localhost:8080
```

Upload any food photo → get top-3 predictions with calories and macronutrients instantly.

<br>

## 🌐 Using the Web App

1. Open **http://localhost:8080** in your browser
2. **Drag and drop** a food image onto the upload zone — or click to browse
3. Click **"Analyse Food"**
4. Results appear instantly:
   - 🥇 Top food prediction with confidence %
   - 🔥 Calorie count with animated gauge (% of 2,000 kcal/day)
   - 💪 Macronutrient breakdown — Protein / Fat / Carbs
   - 🥈🥉 Top-3 ranked predictions with individual confidence bars

**Supported image formats:** JPEG, PNG (max 10 MB)

<br>

## 🗃️ Dataset

This project uses the **Food-101** dataset by Bossard et al. (ECCV 2014).

| | |
|---|---|
| Classes | 101 food categories |
| Total Images | 101,000 |
| Images per class | 1,000 (750 train / 250 test) |

### Download Food-101

| Source | Link |
|--------|------|
| 🏆 Kaggle | [food-101 on Kaggle](https://www.kaggle.com/datasets/dansbecker/food-101) |
| 🎓 ETH Zurich (official) | [data.vision.ee.ethz.ch/cvl/datasets_extra/food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) |

After downloading, extract so the structure is:
```
food-101/
├── images/
│   ├── apple_pie/
│   ├── pizza/
│   └── ...
└── meta/
    ├── train.txt
    ├── test.txt
    └── classes.txt
```

Place the `food-101/` folder in the project root before training.

<br>

## 🧠 Training the Model Yourself

### Option A — Jupyter Notebook (recommended)

```bash
conda activate foodlens
pip install jupyter scikit-learn matplotlib
jupyter notebook food_calorie_estimation_v2.ipynb
```

Run all cells top to bottom. The notebook covers:
- Dataset preparation (filtering 25 classes from Food-101)
- Data augmentation setup
- Phase 1 training — head only (12 epochs, LR=1e-3)
- Phase 2 fine-tuning — top 30% of EfficientNetB0 (15 epochs, LR=5e-5)
- Evaluation on test set
- Saving `food_calorie_savedmodel.keras` and `food_calorie_metadata.json`

**Expected training time:** ~45–50 minutes on CPU (Apple Silicon or modern multi-core)

### Option B — Standalone Script

```bash
conda activate foodlens
python train_food_model.py
```

Outputs:
- `best_food_model_phase1.h5` — Phase 1 checkpoint
- `best_food_model_finetuned.h5` — Phase 2 checkpoint
- `food_calorie_savedmodel.keras` — Production model
- `food_calorie_metadata.json` — Class/calorie/nutrition metadata

<br>

## 🔧 app.py — How It Works

`food_website/app.py` is the Flask server. Here's what it does:

```
Startup
  → Loads food_calorie_savedmodel.keras into memory
  → Loads food_calorie_metadata.json (class map, calorie & nutrition tables)
  → Starts Flask on port 8080

GET  /          → Serves the browser UI (index.html)
POST /predict   → Accepts uploaded image, returns JSON predictions
```

**Prediction pipeline (POST /predict):**
```
Image upload (multipart/form-data)
  → PIL opens image → converts to RGB → resizes to 224×224
  → EfficientNet preprocess_input (ImageNet normalisation)
  → model.predict() → softmax probabilities for 25 classes
  → Top-3 indices extracted → class name, calories, macros looked up
  → Returns JSON: { results: [...], image: "data:image/jpeg;base64,..." }
```

**To change the port**, edit line 84 in `app.py`:
```python
app.run(debug=False, host='0.0.0.0', port=8080)  # change port here
```

**To run in debug mode** (auto-reload on code changes):
```python
app.run(debug=True, host='0.0.0.0', port=8080)
```

<br>

## 📁 What to Include in GitHub

| Include | Skip |
|---------|------|
| `food_website/` | `food_calorie_savedmodel.keras` (19 MB) |
| `train_food_model.py` | `food-101/` (5 GB dataset) |
| `food_calorie_estimation_v2.ipynb` | `food101_train/` (640 MB) |
| `food_calorie_metadata.json` | `food101_test/` (255 MB) |
| `report.md` | `best_food_model_*.h5` (checkpoint files) |
| `README.md` | `.DS_Store` |

<br>

## 📄 Technical Report

A full technical report covering dataset preparation, model architecture, two-phase training strategy, results, and web application design is available in [`report.md`](report.md).

<br>

## 📚 References

- Bossard et al. (2014) — [Food-101 – Mining Discriminative Components with Random Forests](https://link.springer.com/chapter/10.1007/978-3-319-10599-4_29) — ECCV 2014
- Tan & Le (2019) — [EfficientNet: Rethinking Model Scaling for CNNs](https://arxiv.org/abs/1905.11946) — ICML 2019
- USDA FoodData Central — [fdc.nal.usda.gov](https://fdc.nal.usda.gov/)

<br>

## 📝 License

This project is for academic and educational purposes.
Food-101 dataset is subject to its own license — see [ETH Zurich's terms](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/).

---

*Built with TensorFlow 2.21 · Keras 3.14 · Flask 3.1 · EfficientNetB0*
