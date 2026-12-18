# Chest X-Ray Disease Classification (MLOps Project)

Multi-label thoracic disease classification on the **NIH ChestX-ray14** dataset using deep learning (PyTorch DenseNet-121, TorchXRayVision baseline, and TensorFlow/Keras MobileNetV2) with MLflow & DagsHub experiment tracking and Grad-CAM explainability.

---

## Project Structure

```text
mlops_project/
├── data/
│   ├── raw/                  # Place NIH ChestX-ray14 dataset here (gitignored)
│   │   └── .gitkeep
│   └── samples/
│       └── sample_xray.png   # Single sample X-ray for quick testing
├── models/
│   ├── configs/              # Pathology labels & model config JSONs (tracked)
│   │   ├── config.json
│   │   └── model_config.json
│   ├── keras/                # Keras .keras checkpoints (gitignored)
│   │   └── .gitkeep
│   └── pytorch/              # PyTorch .pth checkpoints (gitignored)
│       └── .gitkeep
├── notebooks/
│   ├── 01_keras_mobilenetv2_train_eval.ipynb   # CPU-optimized MobileNetV2 training & eval (15 classes)
│   ├── 02_torchxrayvision_baseline.ipynb       # TorchXRayVision DenseNet-121 baseline
│   └── 03_densenet121_eval_and_gradcam.ipynb   # PyTorch DenseNet-121 audit, ROC, Grad-CAM & confusion matrix
├── reports/
│   ├── figures/              # Generated plots, ROC curves, confusion matrix & prediction analyses
│   └── metrics/              # Evaluation CSVs and CPU training logs
├── src/
│   ├── evaluate_keras_model.py     # Keras model evaluation, single-image prediction & clean model export
│   └── track_mlflow_dagshub.py     # MLflow + DagsHub tracking initialization
├── .gitattributes
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Dataset

This project uses the **NIH ChestX-ray14** dataset (`112,120` frontal-view X-ray images across `images_001`–`images_012` with `Data_Entry_2017.csv`).

Because the dataset is large, it is excluded from Git via `.gitignore`. To run training or evaluation locally:

1. Download the dataset from the [NIH Clinical Center / Kaggle Chest X-ray dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data).
2. Extract it so the folder layout matches:
   ```text
   data/raw/images_data/
   ├── images_001/images/*.png
   ├── ...
   ├── images_012/images/*.png
   └── Data_Entry_2017.csv
   ```

---

## Model Weights

Trained model weights (`*.pth`, `*.keras`) are excluded from Git to keep the repository lightweight. Store or download them into:

- `models/pytorch/`:
  - `best_nih_model.pth` — Fine-tuned PyTorch DenseNet-121 (14 NIH pathologies)
  - `saved_densenet_nih.pth` / `densenet121_nih.pth` — TorchXRayVision pretrained DenseNet-121 baseline
- `models/keras/`:
  - `best_model_cpu_fast.keras` / `final_model_cpu_fast.keras` — CPU-optimized MobileNetV2 (15 classes incl. `Normal`)
  - `mlops_project.keras` / `mlops_project2.keras` — Earlier Keras checkpoints

> **Tip:** To version large model weights alongside code, consider using **DagsHub** (already configured in `src/track_mlflow_dagshub.py`), **Git LFS**, or **GitHub Releases**.

---

## Results Summary

### 1. PyTorch DenseNet-121 (`03_densenet121_eval_and_gradcam.ipynb`)
Evaluated on NIH ChestX-ray14 (14 diseases) — highest overall discriminative performance:

| Pathology | AUC |
| :--- | :---: |
| Emphysema | 0.9075 |
| Cardiomegaly | 0.9059 |
| Edema | 0.9058 |
| Pneumothorax | 0.8955 |
| Effusion | 0.8847 |
| Fibrosis | 0.8434 |
| Mass | 0.8431 |
| Atelectasis | 0.8013 |
| Nodule | 0.7796 |
| Pneumonia | 0.7714 |
| Pleural_Thickening | 0.7631 |
| Consolidation | 0.7528 |
| Infiltration | 0.7146 |
| Hernia | *Insufficient positives in sample* |

- **Exact Match Accuracy:** 21.00%
- **Hamming Score (per-label accuracy):** 76.93%

### 2. Keras MobileNetV2 CPU Baseline (`01_keras_mobilenetv2_train_eval.ipynb`)
Trained for 6 epochs on CPU across 15 labels (14 diseases + `Normal`). Full per-disease metrics are saved in [test_results_final.csv](reports/metrics/test_results_final.csv) and [final_results_with_optimal_thresholds.csv](reports/metrics/final_results_with_optimal_thresholds.csv).

- **Macro AUC (test sample, 3,069 images):** 0.7412
- **Macro F1 (optimal thresholds):** 0.2115
- **Subset Accuracy:** 0.2167

### 3. TorchXRayVision Baseline (`02_torchxrayvision_baseline.ipynb`)
Quick evaluation of pretrained `densenet121-res224-nih` weights:
- **Weighted AUC:** 0.6084

### Visual Reports

Figures generated during evaluation are saved in `reports/figures/`:
- `Figure_1_ROC_Curves.png` — ROC curves per pathology
- `Figure_2_Model_Performance.png` — AUC bar chart across classes
- `Figure_6_Prediction_Analysis.png` — Cardiomegaly prediction breakdown (`00000864_000.png`)
- `Figure_6_Prediction_Analysis_sample.png` — Sample prediction breakdown (`temp.jpeg`)
- `Figure_6_Specific_Evidence.png` — Specific case prediction evidence
- `Figure_7_Confusion_Matrix.png` — Confusion matrix

---

## Setup & Usage

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** `requirements.txt` captures the PyTorch / TorchXRayVision / Flask environment. If you also run the Keras notebook (`01_keras_mobilenetv2_train_eval.ipynb`), `src/evaluate_keras_model.py`, or `src/track_mlflow_dagshub.py`, install the extra packages as needed:
> ```bash
> pip install tensorflow scikit-learn seaborn mlflow dagshub
> ```

### 2. Run Notebooks

Launch Jupyter from the `notebooks/` directory (relative paths assume `notebooks/` as the working directory):

```bash
cd notebooks
jupyter notebook
```

### 3. Run Scripts

Run Python scripts from the repository root:

```bash
python src/evaluate_keras_model.py
python src/track_mlflow_dagshub.py
```

---

## Experiment Tracking

MLflow tracking is configured via DagsHub in `src/track_mlflow_dagshub.py` pointing to:
- Repo owner: `ahmadmuazasad2018`
- Repo name: `mlops-project`

Update the tracking URI in `src/track_mlflow_dagshub.py` if pushing to a different DagsHub project.

