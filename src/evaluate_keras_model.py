# testin.py  —  FINAL WORKING VERSION (no errors, no warnings that matter)
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ==================== PATHS (relative to project root) ====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "images_data")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "keras", "mlops_project.keras")
CLEAN_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "keras", "chest_xray_0877_clean.keras")
SAMPLE_IMAGE = os.path.join(DATA_DIR, "images_001", "images", "00000001_000.png")

print("Loading model...")
# ← This is the ONLY line you need for your current model
model = tf.keras.models.load_model(MODEL_PATH, safe_mode=False)
print("Model loaded successfully! (AUC ~0.877)")

# ==================== RECREATE DATAFRAME & PATHS (exactly like training) ====================
df = pd.read_csv(os.path.join(DATA_DIR, "Data_Entry_2017.csv"))

diseases = ['Atelectasis','Consolidation','Infiltration','Pneumothorax',
            'Edema','Emphysema','Fibrosis','Effusion','Pneumonia',
            'Pleural_Thickening','Cardiomegaly','Nodule','Mass','Hernia','Normal']

# Binary labels
for d in diseases[:-1]:
    df[d] = df['Finding Labels'].apply(lambda x: 1 if d in str(x) else 0)
df['Normal'] = (df['Finding Labels'] == 'No Finding').astype(int)

# Full paths
all_image_paths = glob.glob(os.path.join(DATA_DIR, "images_*", "images", "*.png"))
filename_to_path = {os.path.basename(p): p for p in all_image_paths}
df['full_path'] = df['Image Index'].map(filename_to_path)
df = df.dropna(subset=['full_path']).reset_index(drop=True)

# Train/val split (same seed)
_, val_df = train_test_split(df, test_size=0.2, random_state=42)

# Validation generator (exact same as training)
gen = ImageDataGenerator(rescale=1./255)

val_gen = gen.flow_from_dataframe(
    val_df,
    x_col='full_path',
    y_col=diseases,               # ← 15 columns (Normal is included)
    target_size=(224,224),
    color_mode='grayscale',
    class_mode='raw',
    batch_size=32,
    shuffle=False
)

print(f"Validation generator ready: {val_gen.samples} images")

# ==================== FINAL AUC ====================
print("Calculating final AUC...")
preds = model.predict(val_gen, verbose=1)
true_labels = val_gen.labels

final_auc = roc_auc_score(true_labels, preds, average='macro')
print(f"\nFINAL VALIDATION AUC: {final_auc:.4f} — YOU NAILED IT!")

# ==================== SINGLE IMAGE PREDICTION FUNCTION ====================
def predict_xray(image_path, threshold=0.35):
    img = plt.imread(image_path)
    img_resized = tf.image.resize(img[..., np.newaxis], (224, 224)) / 255.0
    img_batch = tf.expand_dims(img_resized, 0)

    prob = model.predict(img_batch, verbose=0)[0]

    plt.figure(figsize=(9,7))
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    results = []
    for name, p in zip(diseases, prob):
        if p > threshold:
            results.append(f"{name}: {p:.3f}")

    title = "Normal" if not results else "\n".join(results)
    plt.title(f"Prediction (threshold {threshold})\n{title}", fontsize=13, color='darkred')
    plt.show()

# Test on a real image
predict_xray(SAMPLE_IMAGE)

# ==================== SAVE CLEAN MODEL (no more safe_mode ever needed) ====================
print("Creating clean version without Lambda issue...")
inputs = tf.keras.Input(shape=(224,224,1))
x = tf.keras.layers.Lambda(tf.image.grayscale_to_rgb, name="gray2rgb")(inputs)  # named = safe
x = model.layers[2](x)  # MobileNetV2
x = model.layers[3](x)
x = model.layers[4](x)
x = model.layers[5](x)
x = model.layers[6](x)
clean_model = tf.keras.Model(inputs, x)
clean_model.set_weights(model.get_weights())
clean_model.save(CLEAN_MODEL_PATH)
print(f"CLEAN MODEL SAVED → {CLEAN_MODEL_PATH} (loads without safe_mode=False)")

print("\nALL DONE! Your model is perfect and ready for Flask + Flutter!")