# Adversarial Attacks on Metastatic Tissue Classification.

This project investigates the robustness of deep learning models against adversarial attacks, specifically focusing on the **Projected Gradient Descent (PGD)** attack. The study is conducted using the **PatchCamelyon (PCam)** dataset to classify metastatic tissue in histopathologic scans.

## Project Overview

The primary objective of this project is to demonstrate how imperceptible perturbations added to medical images can lead to significant misclassifications by a well-trained model. This highlights the critical need for adversarial robustness in clinical AI applications.

## Dataset: PatchCamelyon (PCam)

- **Source**: The dataset consists of 327,680 color images (96 x 96 pixels) extracted from histopathologic scans of lymph node sections.
- **Task**: Binary classification — identifying the presence or absence of metastatic tissue in the central 32 x 32 pixel region of each patch.
- **Format**: Data is stored and processed using `.h5` files.

## Model Architecture

A custom Convolutional Neural Network (CNN) was developed for this task:
- **Total Parameters**: ~75.6 Million.
- **Key Components**:
    - Multiple `Conv2D` layers for feature extraction.
    - `BatchNormalization` for training stability.
    - `Dense` layers for final classification.
    - `EarlyStopping` and `ReduceLROnPlateau` callbacks for optimization.
- **Performance**: The model achieved a peak validation accuracy of **~87%**.
- **Optimization**: Utilized `EarlyStopping` (patience: 20) and `ReduceLROnPlateau` (factor: 0.5) to ensure stable convergence.

## Metrics & Evaluation

### Base Model Performance
The following metrics were observed during the final stages of training:

| Metric | Training | Validation |
| :--- | :--- | :--- |
| **Accuracy** | 96.90% | 87.08% |
| **Precision** | 96.83% | 88.62% |
| **Recall** | 96.97% | 85.51% |
| **Loss** | 0.0583 | 0.6644 |

### Adversarial Attack Results (PGD)
The model's robustness was tested using the Projected Gradient Descent (PGD) attack across 15 sample images with varying perturbation levels ($\epsilon$) and iteration counts.

| Parameter | Success Rate | Avg. Prediction Change |
| :--- | :--- | :--- |
| **$\epsilon = 0.01$** | 100% | Significant shift (e.g., $0.91 \rightarrow 0.38$) |
| **$\epsilon = 0.03$** | 100% | High confidence misclassification |
| **$\epsilon = 0.05$** | 100% | Total model failure |

**Minimum Attack Configuration**: A successful misclassification was achieved with as little as **$\epsilon = 0.01$ and 10 iterations**, demonstrating that the model is highly vulnerable to perturbations that are imperceptible to the human eye.

## Adversarial Attack Methodology

PGD is a powerful, iterative adversarial attack. It seeks to find a perturbation $\delta$ within an $\epsilon$-ball that maximizes the model's loss for a given input image.

### Methodology
- **Target**: Misclassification (Targeted/Untargeted).
- **Parameters**: 
    - **Epsilon ($\epsilon$)**: The maximum allowed perturbation (tested values: 0.01, 0.03, 0.05).
    - **Alpha ($\alpha$)**: Step size for each iteration.
    - **Iterations**: Number of gradient updates (tested: 10, 20, 40).
- **Tooling**: Implemented using TensorFlow `GradientTape` to compute gradients relative to input pixels.

## Key Results

The model showed high vulnerability to PGD attacks:
- **100% Success Rate**: The attack successfully fooled the model on all test images within the specified $\epsilon$ and iteration ranges.
- **Subtle Perturbations**: Even at $\epsilon = 0.01$, where changes are virtually invisible to the human eye, the model was consistently misled.
- **Visualizations**: The project includes attention maps (using CLIP-based techniques) to visualize how adversarial noise shifts the model's focus.

## Installation & Setup

### Requirements
- Python 3.x
- TensorFlow / Keras
- NumPy
- Matplotlib
- h5py
- Pickle

### Setup
1. Clone the repository.
2. Ensure the PCam dataset (`.h5` files) is placed in the `data/` directory (or update paths in the notebook).
3. Install dependencies:
   ```bash
   pip install tensorflow numpy matplotlib h5py
   ```

## How to Run

Open the `adversise-attack.ipynb` notebook and follow the sections:
1. **Data Loading**: Preprocess the PCam dataset.
2. **Model Training**: Train the base CNN model (or load `pcam_cnn_final.h5`).
3. **Attack Implementation**: Define the `pgd_attack` function.
4. **Evaluation**: Run the attack scripts to generate success metrics and visualizations.

## License

This project is licensed under the MIT License.
