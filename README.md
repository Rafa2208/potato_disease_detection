# Potato Leaf Disease Detection

A Flask web app that detects diseases in potato leaves from an uploaded photo. It uses a **hybrid deep learning + machine learning pipeline**: a pretrained **ResNet50** extracts image features, **SMOTE** balances the classes, and a **Random Forest** classifier predicts the disease with a confidence score.

**Test accuracy: 98.67%** | **5-fold CV accuracy: ~97.9%**

## Demo

![App Screenshot](static/app_screenshot.png)

## Classes

| Label | Description |
|-------|-------------|
| Early Blight | Fungal disease caused by *Alternaria solani*; affects leaves, stems and fruits, with dark concentric rings on leaves |
| Late Blight | Caused by *Phytophthora infestans*; water-soaked lesions on leaves, stems and fruits, spreads quickly in humid conditions and can cause severe crop losses |
| Healthy | Green, robust leaves and stems with no lesions, spots or discoloration |

## How It Works

```
Leaf image
    │
    ▼
Resize (224×224) → Normalize (ImageNet mean/std)
    │
    ▼
ResNet50 (final FC layer replaced by Identity) → 2048-dim feature vector
    │
    ▼
Random Forest (trained on SMOTE-balanced features) → class + probability
    │
    ▼
Web page shows predicted disease, confidence (%) and the uploaded image
```

## Methodology

### 1. Dataset and preprocessing
Images are loaded with `torchvision.datasets.ImageFolder` (folder names = class labels), resized to 224×224 and normalized with ImageNet statistics to match the pretrained ResNet50 input.

### 2. Feature extraction (ResNet50)
A pretrained ResNet50 with its final classification layer replaced by `nn.Identity()` is used in evaluation mode as a fixed feature extractor, producing a 2048-dimensional vector per image.

The chart below shows the 10 most important features (by index) according to the Random Forest.

![Top 10 Feature Importances](static/feature_importance.png)

### 3. Handling class imbalance (SMOTE)
The dataset was imbalanced: Early Blight and Late Blight had about 1000 samples each, while Healthy had only about 150. SMOTE (Synthetic Minority Over-sampling Technique) generated synthetic samples in the feature space so that every class ended up with 1000 samples.

![Class distribution before and after SMOTE](static/class_distribution_smote.png)

### 4. Classification (Random Forest)
The resampled features were split into training and testing sets (600 test samples, 200 per class). A Random Forest classifier was trained on the training set and evaluated with 5-fold cross-validation.

## Results

### Cross-validation accuracy (5 folds)

| Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|--------|--------|--------|--------|--------|
| 0.9833 | 0.9792 | 0.9771 | 0.9792 | 0.9771 |

### Test set performance

**Test accuracy: 0.9867**

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Early Blight | 0.99 | 0.98 | 0.99 | 200 |
| Late Blight | 0.97 | 0.99 | 0.98 | 200 |
| Healthy | 0.99 | 0.99 | 0.99 | 200 |
| **Accuracy** | | | **0.99** | 600 |
| Macro avg | 0.99 | 0.99 | 0.99 | 600 |
| Weighted avg | 0.99 | 0.99 | 0.99 | 600 |

### Confusion matrix

![Confusion Matrix](static/confusion_matrix.png)

## Tech Stack

- **Backend:** Python, Flask
- **Deep learning:** PyTorch, torchvision (ResNet50)
- **Machine learning:** scikit-learn (Random Forest), imbalanced-learn (SMOTE)
- **Visualization:** Matplotlib, Seaborn
- **Image handling:** Pillow, NumPy, joblib
- **Deployment:** Render (`render.yaml`)

## Project Structure

```
potato_disease_detection/
├── app.py                         # Flask app: model loading, preprocessing, prediction route
├── resnet_feature_extractor.pth   # Saved ResNet50 weights (feature extractor)
├── random_forest_model.pkl        # Trained Random Forest classifier
├── requirements.txt               # Python dependencies
├── render.yaml                    # Render deployment config
├── templates/
│   └── index.html                 # Upload form and results page
└── static/                        # Uploaded images and README screenshots
    ├── app_screenshot.png
    ├── feature_importance.png
    ├── class_distribution_smote.png
    └── confusion_matrix.png
```

## Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
git clone https://github.com/Rafa2208/potato_disease_detection.git
cd potato_disease_detection

# (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## Usage

1. Open the app in your browser.
2. Click **Choose File** and select a potato leaf image.
3. Click **Predict**.
4. View the predicted disease, the confidence score and the uploaded image.

## Routes

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Home page with the upload form |
| `/predict` | POST | Accepts an image file, returns the prediction and confidence |

## Discussion

**Strengths**
- The pretrained ResNet50 speeds up training and gives rich features.
- SMOTE reduces the problems caused by class imbalance.
- Random Forest is robust and offers some interpretability, especially on balanced data.

**Limitations**
- SMOTE may create less realistic synthetic samples in high-dimensional feature space.
- Random Forests do not exploit the spatial structure of images.
- The whole pipeline depends on pretrained weights.
- The model knows only three classes; other diseases or non-potato images will still be forced into one of them.
- `debug=True` in `app.py` is for development only; turn it off in production.

## Future Work

- Fine-tune ResNet50 end-to-end instead of freezing it
- Visualize features with PCA or t-SNE
- Compare other classifiers (SVM, Gradient Boosting)
- Try ADASYN or ensemble-based rebalancing
- Validate that uploads are actually leaves, and use unique filenames for uploads

## References

- He, H., & Garcia, E. A. (2009). *Learning from imbalanced data.* IEEE TKDE.
- Breiman, L. (2001). *Random Forests.* Machine Learning.
- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). *ImageNet Classification with Deep Convolutional Neural Networks.*
- Chawla, N. V., et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR.
- [PyTorch](https://pytorch.org/docs/stable/), [scikit-learn](https://scikit-learn.org/stable/) and [imbalanced-learn](https://imbalanced-learn.org/stable/) documentation

## Author

**Rafa** (MSDS24R013), Machine Learning (MSDS 202), Department of Computer Science (DS)  
GitHub: [Rafa2208](https://github.com/Rafa2208)

