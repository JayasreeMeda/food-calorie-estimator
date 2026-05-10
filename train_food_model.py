"""
Food Calorie Estimation — EfficientNetB0 two-phase training
Run with: /opt/anaconda3/envs/tfclean/bin/python train_food_model.py
"""
import os, json, random, shutil, warnings, time
import numpy as np
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from pathlib import Path
from collections import defaultdict

tf.config.threading.set_intra_op_parallelism_threads(0)
tf.config.threading.set_inter_op_parallelism_threads(0)

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

# ── Config ─────────────────────────────────────────────────────────────────
BASE_DIR      = Path('food-101')
IMAGES_DIR    = BASE_DIR / 'images'
META_DIR      = BASE_DIR / 'meta'
TRAIN_DIR     = Path('food101_train')
TEST_DIR      = Path('food101_test')
MODEL_CKPT    = 'best_food_model_phase1.h5'
FINETUNE_CKPT = 'best_food_model_finetuned.h5'
SAVED_MODEL   = 'food_calorie_savedmodel'

IMG_SIZE      = 224
BATCH_SIZE    = 16



MAX_TRAIN     = 500   # images per class for training
MAX_TEST      = 200   # images per class for test
EPOCHS_HEAD   = 12
EPOCHS_FINE   = 15
LR_HEAD       = 1e-3
LR_FINE       = 5e-5

SELECTED_CLASSES = [
    'apple_pie', 'baby_back_ribs', 'caesar_salad', 'cheesecake',
    'chicken_curry', 'chicken_wings', 'chocolate_cake', 'donuts',
    'eggs_benedict', 'french_fries', 'fried_rice', 'hamburger',
    'hot_dog', 'ice_cream', 'lasagna', 'nachos', 'omelette',
    'pad_thai', 'pancakes', 'pizza', 'ramen', 'samosa',
    'sushi', 'tacos', 'waffles'
]
N_CLASSES = len(SELECTED_CLASSES)
print(f'\n{"="*60}')
print(f'Food Calorie Estimation — EfficientNetB0')
print(f'TF {tf.__version__} | Classes: {N_CLASSES} | Batch: {BATCH_SIZE}')
print(f'{"="*60}\n')

# ── Prepare data ───────────────────────────────────────────────────────────
def prepare_subset(meta_txt, src, dest, classes, max_per_class=None):
    if dest.exists():
        print(f'  {dest} already exists — skipping copy.')
        return
    class_images = defaultdict(list)
    with open(meta_txt) as f:
        for line in f:
            line = line.strip()
            if '/' in line:
                cls, img_id = line.split('/')
                if cls in classes:
                    class_images[cls].append(img_id)
    for cls, imgs in class_images.items():
        if max_per_class:
            imgs = imgs[:max_per_class]
        (dest / cls).mkdir(parents=True, exist_ok=True)
        for img_id in imgs:
            s = src / cls / f'{img_id}.jpg'
            d = dest / cls / f'{img_id}.jpg'
            if s.exists() and not d.exists():
                shutil.copy(s, d)
    total = sum(len(list(p.iterdir())) for p in dest.iterdir() if p.is_dir())
    print(f'  Prepared {dest}: {total} images across {len(list(dest.iterdir()))} classes')

print('Preparing datasets...')
prepare_subset(META_DIR/'train.txt', IMAGES_DIR, TRAIN_DIR, SELECTED_CLASSES, MAX_TRAIN)
prepare_subset(META_DIR/'test.txt',  IMAGES_DIR, TEST_DIR,  SELECTED_CLASSES, MAX_TEST)

# ── Data generators ────────────────────────────────────────────────────────
print('\nBuilding data generators...')
train_aug = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.10,
    zoom_range=0.20,
    horizontal_flip=True,
    brightness_range=[0.75, 1.25],
    fill_mode='nearest',
    validation_split=0.15
)
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = train_aug.flow_from_directory(
    TRAIN_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='categorical',
    subset='training', seed=SEED
)
val_gen = train_aug.flow_from_directory(
    TRAIN_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='categorical',
    subset='validation', seed=SEED
)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)
CLASS_MAP = {v: k for k, v in train_gen.class_indices.items()}
print(f'  Train: {train_gen.n} | Val: {val_gen.n} | Test: {test_gen.n}')

# ── Model builder ──────────────────────────────────────────────────────────
def build_model(n_classes, img_size=224, unfreeze_top_pct=0.0):
    inputs = layers.Input(shape=(img_size, img_size, 3))
    base   = EfficientNetB0(include_top=False, weights='imagenet', input_tensor=inputs)
    if unfreeze_top_pct == 0.0:
        base.trainable = False
    else:
        base.trainable = True
        freeze_until = int(len(base.layers) * (1.0 - unfreeze_top_pct))
        for layer in base.layers[:freeze_until]:
            layer.trainable = False
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.40)(x)
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(n_classes, activation='softmax', dtype='float32')(x)
    return Model(inputs, outputs)

# ── Phase 1: Train head ────────────────────────────────────────────────────
print('\n' + '='*60)
print('PHASE 1: Training head (EfficientNetB0 base frozen)')
print('='*60)
model = build_model(N_CLASSES)
trainable = sum(np.prod(v.shape) for v in model.trainable_variables)
total     = sum(np.prod(v.shape) for v in model.variables)
print(f'Trainable: {trainable:,} / {total:,} params\n')

model.compile(
    optimizer=Adam(LR_HEAD),
    loss=CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')]
)
cb1 = [
    ModelCheckpoint(MODEL_CKPT, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
]
t0 = time.time()
history1 = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_HEAD, callbacks=cb1)
print(f'\nPhase 1 done in {(time.time()-t0)/60:.1f} min')
print(f'Best val_accuracy: {max(history1.history["val_accuracy"]):.4f}')

# ── Phase 2: Fine-tune ─────────────────────────────────────────────────────
print('\n' + '='*60)
print('PHASE 2: Fine-tuning top 30% of EfficientNetB0')
print('='*60)
model_ft = build_model(N_CLASSES, unfreeze_top_pct=0.30)
model_ft.load_weights(MODEL_CKPT)
trainable_ft = sum(np.prod(v.shape) for v in model_ft.trainable_variables)
print(f'Trainable: {trainable_ft:,} / {total:,} params\n')

model_ft.compile(
    optimizer=Adam(LR_FINE),
    loss=CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')]
)
cb2 = [
    ModelCheckpoint(FINETUNE_CKPT, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.4, patience=3, min_lr=1e-7, verbose=1)
]
t1 = time.time()
history2 = model_ft.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_FINE, callbacks=cb2)
print(f'\nPhase 2 done in {(time.time()-t1)/60:.1f} min')
print(f'Best val_accuracy: {max(history2.history["val_accuracy"]):.4f}')

# ── Evaluate ───────────────────────────────────────────────────────────────
print('\n' + '='*60)
print('EVALUATION on test set')
print('='*60)
best_model = keras.models.load_model(FINETUNE_CKPT)
test_gen.reset()
results = best_model.evaluate(test_gen, verbose=1)
print(f'\nTest Loss     : {results[0]:.4f}')
print(f'Test Top-1 Acc: {results[1]*100:.2f}%')
print(f'Test Top-3 Acc: {results[2]*100:.2f}%')

# Per-class accuracy
from sklearn.metrics import confusion_matrix
test_gen.reset()
y_probs = best_model.predict(test_gen, verbose=0)
y_pred  = np.argmax(y_probs, axis=1)
y_true  = test_gen.classes
labels  = list(test_gen.class_indices.keys())
cm = confusion_matrix(y_true, y_pred)
per_class_acc = cm.diagonal() / cm.sum(axis=1)
print('\nPer-class accuracy:')
for i, cls in enumerate(labels):
    print(f'  {cls:<28} {per_class_acc[i]*100:5.1f}%')

# ── Save model ─────────────────────────────────────────────────────────────
print('\n' + '='*60)
print('SAVING MODEL')
print('='*60)

CALORIE_MAP = {
    'apple_pie':320,'baby_back_ribs':300,'caesar_salad':360,'cheesecake':400,
    'chicken_curry':300,'chicken_wings':430,'chocolate_cake':440,'donuts':300,
    'eggs_benedict':500,'french_fries':400,'fried_rice':400,'hamburger':540,
    'hot_dog':290,'ice_cream':270,'lasagna':350,'nachos':560,'omelette':300,
    'pad_thai':490,'pancakes':340,'pizza':285,'ramen':550,'samosa':260,
    'sushi':350,'tacos':300,'waffles':350
}
NUTRITION_MAP = {
    'apple_pie':     {'protein':3,  'fat':14,'carbs':49},
    'baby_back_ribs':{'protein':24, 'fat':18,'carbs':4},
    'caesar_salad':  {'protein':10, 'fat':26,'carbs':16},
    'cheesecake':    {'protein':7,  'fat':18,'carbs':36},
    'chicken_curry': {'protein':22, 'fat':12,'carbs':20},
    'chicken_wings': {'protein':32, 'fat':27,'carbs':3},
    'chocolate_cake':{'protein':5,  'fat':20,'carbs':55},
    'donuts':        {'protein':3,  'fat':14,'carbs':35},
    'eggs_benedict': {'protein':25, 'fat':30,'carbs':26},
    'french_fries':  {'protein':4,  'fat':19,'carbs':53},
    'fried_rice':    {'protein':10, 'fat':12,'carbs':58},
    'hamburger':     {'protein':28, 'fat':25,'carbs':42},
    'hot_dog':       {'protein':10, 'fat':16,'carbs':22},
    'ice_cream':     {'protein':3,  'fat':14,'carbs':32},
    'lasagna':       {'protein':18, 'fat':14,'carbs':32},
    'nachos':        {'protein':15, 'fat':28,'carbs':58},
    'omelette':      {'protein':16, 'fat':21,'carbs':2},
    'pad_thai':      {'protein':22, 'fat':15,'carbs':60},
    'pancakes':      {'protein':6,  'fat':9, 'carbs':54},
    'pizza':         {'protein':12, 'fat':10,'carbs':33},
    'ramen':         {'protein':25, 'fat':14,'carbs':66},
    'samosa':        {'protein':5,  'fat':12,'carbs':30},
    'sushi':         {'protein':15, 'fat':4, 'carbs':50},
    'tacos':         {'protein':16, 'fat':12,'carbs':30},
    'waffles':       {'protein':7,  'fat':11,'carbs':53},
}

best_model.save(SAVED_MODEL)
meta = {
    'class_map':     CLASS_MAP,
    'calorie_map':   CALORIE_MAP,
    'nutrition_map': NUTRITION_MAP,
    'img_size':      IMG_SIZE,
    'n_classes':     N_CLASSES,
    'classes':       SELECTED_CLASSES,
    'test_top1_acc': float(results[1]),
    'test_top3_acc': float(results[2]),
}
with open(f'{SAVED_MODEL}/metadata.json', 'w') as f:
    json.dump(meta, f, indent=2)

best_val = max(history1.history['val_accuracy'] + history2.history['val_accuracy'])
print(f'\n  {MODEL_CKPT}       <- Phase-1 best')
print(f'  {FINETUNE_CKPT}  <- Phase-2 best (final)')
print(f'  {SAVED_MODEL}/      <- SavedModel + metadata.json')
print(f'\n  Best val accuracy : {best_val*100:.2f}%')
print(f'  Test Top-1 acc    : {results[1]*100:.2f}%')
print(f'  Test Top-3 acc    : {results[2]*100:.2f}%')
print(f'\n  Total training time: {(time.time()-t0)/60:.1f} min')
print('\nDone!')
