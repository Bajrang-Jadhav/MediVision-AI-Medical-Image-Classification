# MediVision AI – Medical Image Classification

Deep Learning-based chest X-ray classification system for detecting **NORMAL** vs **PNEUMONIA** cases using PyTorch, comparing a Custom CNN and transfer learning architectures (**DenseNet121**, **EfficientNet-B0**, **ResNet50**) with **Grad-CAM** explainability.

---

## Objectives
1. Classify chest X-ray images into `NORMAL` and `PNEUMONIA` classes.
2. Explore and preprocess chest X-ray datasets (`train: 280`, `val: 40`, `test: 80` in the curated split).
3. Train and evaluate a Custom CNN alongside pretrained transfer-learning models (`DenseNet121`, `EfficientNet-B0`, `ResNet50`).
4. Compare model performance across Accuracy, Precision, Sensitivity, Specificity, and F1-Score.
5. Visualize model attention and clinical explainability using Grad-CAM.

---

## Repository Structure

```text
MediVision-AI-Medical-Image-Classification/
├── 01_Dataset/              # Dataset placeholder (.gitkeep; raw images ignored via .gitignore)
├── 02_Notebooks/            # End-to-end Jupyter notebooks (01 to 12)
│   ├── 01_Environment_Setup.ipynb
│   ├── 02_Dataset_Collection.ipynb
│   ├── 03_Data_Exploration.ipynb
│   ├── 04_Image_Preprocessing.ipynb
│   ├── 05_CNN_Model.ipynb
│   ├── 06_DenseNet121_Model.ipynb
│   ├── 07_EfficientNet_Model.ipynb
│   ├── 08_ResNet50_Model.ipynb
│   ├── 09_Model_Comparison.ipynb
│   ├── 10_Model_Evaluation.ipynb
│   ├── 11_GradCAM_Explainability.ipynb
│   └── 12_Final_Model_Testing.ipynb
├── 03_Models/               # Saved PyTorch model weights (.pth)
├── 05_Results/              # Evaluation CSVs, training histories, and Grad-CAM outputs
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Model Comparison Results

Evaluated on the test set (`05_Results/all_models_comparison.csv`):

| Model | Test Accuracy (%) | NORMAL Precision (%) | PNEUMONIA Precision (%) | Sensitivity (%) | Specificity (%) | PNEUMONIA F1 (%) | Macro F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121** | **78.75** | 74.47 | **84.85** | 70.00 | **87.50** | 76.71 | **78.59** |
| **Custom CNN** | 73.75 | **82.76** | 68.63 | **87.50** | 60.00 | **76.92** | 73.24 |
| **EfficientNetB0** | 71.25 | 71.79 | 70.73 | 72.50 | 70.00 | 71.60 | 71.25 |
| **ResNet50** | 58.75 | 68.42 | 55.74 | 85.00 | 32.50 | 67.33 | 55.70 |

**DenseNet121** achieved the highest overall Test Accuracy (**78.75%**) and Macro F1 (**78.59%**), and was selected for final evaluation and Grad-CAM explainability.

---

## Setup & Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Bajrang-Jadhav/MediVision-AI-Medical-Image-Classification.git
   cd MediVision-AI-Medical-Image-Classification
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Place the chest X-ray dataset inside `01_Dataset/` (see `02_Notebooks/02_Dataset_Collection.ipynb` for dataset collection/setup), then run the notebooks in `02_Notebooks/` in order (`01` through `12`).

---

## Tech Stack
- **Deep Learning:** PyTorch, Torchvision
- **Computer Vision & Explainability:** OpenCV, Pillow, Albumentations, Grad-CAM
- **Data & Evaluation:** NumPy, Pandas, Scikit-learn, Torchmetrics
- **Visualization & Logging:** Matplotlib, Seaborn, TensorBoard, tqdm
