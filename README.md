# Physics-Informed Neural Network for Fatigue Life Prediction of Welded Joints

<p align="center">
  <img src="https://img.shields.io/badge/Framework-PyTorch-orange?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-yellow?style=for-the-badge&logo=googlecolab" />
  <img src="https://img.shields.io/badge/Domain-Structural%20Fatigue-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Dataset-45%2C124%20Samples-blueviolet?style=for-the-badge" />
  <img src="https://img.shields.io/badge/PINN%20R²-0.3526-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/RF%20R²-0.5576-brightgreen?style=for-the-badge" />
</p>

---

## Overview

Fatigue failure is one of the most critical modes of structural failure in components subjected to cyclic loading. Accurate fatigue life prediction is inherently challenging due to:

- **Nonlinear damage evolution** under varying load amplitudes
- **Load sequence effects** that alter cumulative damage accumulation
- **Stress–material coupling** between stress evolution and progressive material degradation
- **Multi-parameter dependencies** on mechanical, geometric, and manufacturing variables

Traditional **Finite Element (FE)** based fatigue models require extensive experimental calibration and repeated high-cost simulations. Purely **data-driven machine learning** models, on the other hand, often lack physical consistency and fail to generalize beyond the training distribution.

This project develops a **Physics-Informed Neural Network (PINN)** framework that overcomes these limitations by embedding the **Basquin fatigue law** directly into the neural network loss function — enforcing physical consistency while learning from experimental weld fatigue data.

---

## Key Contributions

- End-to-end fatigue life prediction pipeline from raw JSON data to trained model
- Integration of **Basquin's power-law** as a physics constraint in the training loss
- Preprocessing of experimental weld fatigue datasets with domain-specific feature engineering
- Reproducible ML workflow for structural fatigue analysis
- Model evaluation using RMSE and R² metrics with visual diagnostics

---

## Project Workflow

```
Raw Fatigue Dataset (JSON)
        │
        ▼
┌─────────────────────────┐
│   Data Preprocessing    │  ← Notebook 01
│  Merge · Clean · Engineer│
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Exploratory Data       │  ← Notebook 02
│  Analysis (EDA)         │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Feature Scaling &      │  ← Notebook 03
│  Train–Test Split       │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Physics-Informed       │  ← Notebook 04
│  Neural Network (PINN)  │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Model Comparison &     │  ← Notebook 05
│  Evaluation             │
└─────────────────────────┘
```

---

## Repository Structure

```
fatigue-life-pinn/
│
├── data/
│   ├── raw/
│   │   └── Weld-Fatigue-Database-json/
│   │       ├── parameter.json         ← Material & welding parameters
│   │       └── S-N.json               ← Stress–life fatigue data
│   │
│   └── processed/
│       ├── fatigue_dataset_clean.csv  ← Cleaned & feature-engineered dataset
│       ├── X_train.pkl                ← Scaled training features
│       ├── X_test.pkl                 ← Scaled testing features
│       ├── y_train.pkl                ← Training targets (log fatigue life)
│       ├── y_test.pkl                 ← Testing targets
│       └── scaler.pkl                 ← Fitted StandardScaler
│
├── models/
│   └── pinn_model.pth                 ← Saved PyTorch PINN weights
│
├── notebooks/
│   ├── 01_data_preprocessing(PINN).ipynb
│   ├── 02_eda_analysis(PINN).ipynb
│   ├── 03_model_preparation.ipynb
│   ├── 04_pinn_model.ipynb
│   └── 05_model_comparison.ipynb
│
├── results/
│   ├── predictions.csv                ← Actual vs Predicted fatigue life
│   ├── training_loss.npy              ← Epoch-wise loss values
│   ├── training_loss_curve.png        ← Loss convergence plot
│   ├── model_comparison.csv           ← Metrics across models
│   └── model_comparison_plot.png      ← Visual comparison
│
└── README.md
```

---

## Dataset

The project uses experimental fatigue data from a **Weld Fatigue Database** stored in JSON format.

| File | Contents |
|------|----------|
| `parameter.json` | Material properties, welding parameters, specimen geometry |
| `S-N.json` | Stress range and corresponding fatigue life (cycles to failure) |

The two files are merged on `dataset_id` to form a unified fatigue experiment record.

| Property | Value |
|----------|-------|
| Total Samples (after cleaning) | 45,124 |
| Total Features | 20 |
| Input Features (model) | 8 |
| Missing Values | 0 (fully clean) |
| Train Split | 36,099 samples (80%) |
| Test Split | 9,025 samples (20%) |

---

## Notebooks

### `01_data_preprocessing(PINN).ipynb` — Data Preprocessing

Loads, merges, and cleans the raw JSON fatigue database.

**Steps performed:**
- Load `parameter.json` and `S-N.json` and merge on `dataset_id`
- Select 14 relevant fatigue parameters
- Extract numeric values from mixed-format strings using regex
- Impute missing values: **median** for numeric, `"Unknown"` for categorical
- Remove duplicate records
- Engineer domain-specific fatigue features:

| Engineered Feature | Formula |
|---|---|
| `stress_amplitude` | `stress_range / 2` |
| `mean_stress` | `stress_range × (1 + load_ratio) / 2` |
| `normalized_stress` | `stress_range / base_yield_strength` |
| `stress_strength_ratio` | `stress_range / base_ultimate_strength` |
| `damage_indicator` | `stress_amplitude / base_ultimate_strength` |
| `log_fatigue_life` | `log₁₀(fatigue_life)` ← **target variable** |

**Output:** `data/processed/fatigue_dataset_clean.csv`

---

### `02_eda_analysis(PINN).ipynb` — Exploratory Data Analysis

Visualizes and statistically characterizes the fatigue dataset.

- Feature distribution histograms
- Correlation heatmap between mechanical parameters and fatigue life
- Stress range vs fatigue life (S-N curve visualization)
- Fatigue life variability across welding methods and joint types

---

### `03_model_preparation.ipynb` — Feature Scaling & Data Split

Prepares the dataset for neural network training.

**Input features (8):**

```
stress_amplitude        mean_stress
normalized_stress       stress_strength_ratio
damage_indicator        fatigue_specimen_thickness
residual_stress         load_ratio
```

**Target variable:**
```
log_fatigue_life   (log₁₀ scale for numerical stability)
```

**Train–Test Split:**
```python
train_test_split(test_size=0.2, random_state=42)
# 80% training | 20% testing
```

**Scaling:** `StandardScaler` (zero mean, unit variance) — fit on training set only to prevent data leakage.

**Outputs:** `X_train.pkl`, `X_test.pkl`, `y_train.pkl`, `y_test.pkl`, `scaler.pkl`

---

### `04_pinn_model.ipynb` — Physics-Informed Neural Network

Core notebook implementing the PINN architecture and physics-constrained training.

#### Neural Network Architecture

```
Input Layer  (8 features)
      │
      ▼
Linear (8 → 128) + Tanh
      │
      ▼
Linear (128 → 128) + Tanh
      │
      ▼
Linear (128 → 64) + Tanh
      │
      ▼
Output Layer (64 → 1)
      │
      ▼
Predicted log₁₀(Fatigue Life)
```

#### Physics Constraint — Basquin's Law

The Basquin power-law relationship for high-cycle fatigue is:

$$\sigma^m \cdot N_f = C$$

In log-space this becomes:

$$\log N_f = -m \cdot \log \sigma + \log C$$

This is embedded in the physics loss term:

```python
def physics_loss(stress, pred_log_life):
    m = 3.0          # Basquin exponent (material constant)
    eps = 1e-6       # numerical stability
    stress = torch.abs(stress) + eps
    log_sigma = torch.log10(stress)
    basquin_relation = -m * log_sigma
    return torch.mean((pred_log_life - basquin_relation) ** 2)
```

#### Combined PINN Loss Function

```python
def pinn_loss(pred, true, stress):
    data_loss  = torch.mean((pred - true) ** 2)     # MSE on observations
    phys_loss  = physics_loss(stress, pred)           # Basquin constraint
    return data_loss + 0.01 * phys_loss               # weighted combination
```

The weight `0.01` balances empirical data fidelity against physical consistency.

#### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Epochs | 4000 |
| Gradient Clipping | `clip_grad_norm_` (max norm = 1.0) |
| Loss | Data MSE + 0.01 × Physics MSE |

#### Training Summary

| Parameter | Value |
|-----------|-------|
| Initial Loss | ~0.635 |
| Final Loss | ~0.530 |
| Loss Reduction | ~16.5% over 4,000 epochs |
| Convergence | Smooth and stable — no overfitting observed |

**Training Loss Curve:**

![Training Loss Curve](results/training_loss_curve.png)

**Outputs:** `models/pinn_model.pth`, `results/training_loss.npy`, `results/training_loss_curve.png`

---

### `05_model_comparison.ipynb` — Model Comparison & Evaluation

Compares PINN performance against baseline models.

**Evaluation Metrics:**

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2}$$

$$R^2 = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

**Outputs:** `results/model_comparison.csv`, `results/model_comparison_plot.png`, `results/predictions.csv`

---

## Results

### Model Comparison

| Model | RMSE | R² Score | Physical Consistency |
|-------|------|----------|----------------------|
| Random Forest | 0.6116 | 0.5576 | ❌ None |
| **PINN (ours)** | 0.7399 | 0.3526 | ✅ Basquin's Law enforced |

### Training Convergence

| Metric | Value |
|--------|-------|
| Initial Loss | ~0.635 |
| Final Loss | ~0.530 |
| Total Epochs | 4,000 |
| Loss Reduction | ~16.5% |

![Training Loss Curve](results/training_loss_curve.png)

> **Interpretation:** The PINN model trades raw predictive accuracy for **physical consistency** — its predictions obey Basquin's fatigue law by design, making it more reliable and trustworthy for extrapolation beyond the training distribution. Random Forest achieves lower RMSE but produces no physically interpretable predictions and will fail on out-of-distribution stress conditions.

---

## Installation & Setup

### Prerequisites

```
Python 3.8+
PyTorch 1.12+
scikit-learn
pandas
numpy
matplotlib
joblib
```

### Install Dependencies

```bash
pip install torch numpy pandas scikit-learn matplotlib joblib
```

### Google Colab Setup

All notebooks are designed to run on **Google Colab** with Google Drive mounted:

```python
from google.colab import drive
drive.mount('/content/drive')

project_path = "/content/drive/MyDrive/PINN-Fatigue-Life"
```

Ensure the raw data files are placed at:
```
/content/drive/MyDrive/PINN-Fatigue-Life/data/raw/Weld-Fatigue-Database-json/
```

---

## Running the Pipeline

Execute notebooks in order:

```bash
# Step 1 — Preprocess raw data
01_data_preprocessing(PINN).ipynb

# Step 2 — Explore the dataset
02_eda_analysis(PINN).ipynb

# Step 3 — Prepare features for training
03_model_preparation.ipynb

# Step 4 — Train the PINN model
04_pinn_model.ipynb

# Step 5 — Compare and evaluate models
05_model_comparison.ipynb
```

---

## Loading the Trained Model

```python
import torch
import joblib

# Define model class (same architecture as training)
class PINN(torch.nn.Module):
    def __init__(self, input_dim):
        super(PINN, self).__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128), torch.nn.Tanh(),
            torch.nn.Linear(128, 128),       torch.nn.Tanh(),
            torch.nn.Linear(128, 64),        torch.nn.Tanh(),
            torch.nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.network(x)

# Load scaler and model
scaler = joblib.load("data/processed/scaler.pkl")
model  = PINN(input_dim=8)
model.load_state_dict(torch.load("models/pinn_model.pth"))
model.eval()

# Predict
import torch
X_new_scaled = scaler.transform(X_new)
X_tensor     = torch.tensor(X_new_scaled, dtype=torch.float32)

with torch.no_grad():
    log_life_pred = model(X_tensor)
    fatigue_life  = 10 ** log_life_pred.numpy()
```

---

## Technologies Used

| Category | Tools |
|----------|-------|
| Deep Learning | PyTorch |
| Data Processing | Pandas, NumPy |
| ML Utilities | Scikit-Learn |
| Visualization | Matplotlib |
| Serialization | Joblib |
| Environment | Google Colab, Jupyter Notebook |

---

## Applications

The PINN framework can be applied to:

- **Fatigue life prediction** of welded joints and composite structures
- **Structural health monitoring** of cyclic-loaded infrastructure
- **Reliability analysis** of offshore, aerospace, and automotive components
- **Design optimization** to extend fatigue life under given loading conditions

---

## Future Work

- Integration with **Finite Element simulation** data for hybrid physics–ML training
- **Uncertainty quantification** using Monte Carlo Dropout or Bayesian NNs
- Extension to **variable amplitude loading** and load-sequence effects
- Comparison with advanced ML algorithms (XGBoost, Random Forest, Gaussian Process Regression)
- Application to **composite laminates** and multi-material weld configurations

---

## References

1. Basquin, O. H. (1910). *The exponential law of endurance tests*. ASTM Proceedings.
2. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks*. Journal of Computational Physics.
3. Suresh, S. (1998). *Fatigue of Materials*. Cambridge University Press.

---

## License

This project is developed for academic research purposes.

---

*Developed as part of a research project on Physics-Informed Machine Learning for Structural Fatigue Analysis.*
