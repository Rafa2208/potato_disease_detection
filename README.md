# Potato Leaf Disease Detection

A Flask web app that detects diseases in potato plant leaves from an uploaded photo. It uses a **hybrid deep learning + machine learning pipeline**: a pretrained **ResNet50** extracts image features, and a **Random Forest** classifier predicts the disease class with a confidence score.

## Classes

| Label | Description |
|-------|-------------|
| Early Blight | Fungal disease (*Alternaria solani*) causing dark concentric spots on leaves |
| Late Blight | Disease (*Phytophthora infestans*) causing water-soaked lesions that spread fast |
| Healthy | No visible disease |

## How It Works

```
Uploaded leaf image
        │
        ▼
Resize (224×224) → Tensor → Normalize (ImageNet mean/std)
        │
        ▼
ResNet50 (final FC layer removed) → 2048-dim feature vector
        │
        ▼
Random Forest classifier → class + probability
        │
        ▼
Web page shows: predicted disease, confidence (%), uploaded image
```

1. The user uploads a leaf image through the web interface.
2. The image is saved to `static/` and preprocessed to match ResNet50's expected input.
3. ResNet50 (with its classification head replaced by `nn.Identity()`) is used purely as a feature extractor.
4. The Random Forest model predicts the class and its probability (shown as a confidence percentage).
5. The result and the image are rendered back in `index.html`.

## Tech Stack

- **Backend:** Python, Flask
- **Deep learning:** PyTorch, torchvision (ResNet50)
- **Machine learning:** scikit-learn (Random Forest), joblib
- **Image handling:** Pillow, NumPy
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
└── static/                        # Uploaded images and static assets
```

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/Rafa2208/potato_disease_detection.git
cd potato_disease_detection

# (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## Usage

1. Open the app in your browser.
2. Click **Choose File** and select a potato leaf image (JPG/PNG).
3. Click **Predict**.
4. View the predicted disease and the confidence score.

## Routes

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Home page with the upload form |
| `/predict` | POST | Accepts an image file, returns the prediction and confidence |

## Notes and Limitations

- Works best on clear, well-lit photos of a single leaf; accuracy may drop on cluttered backgrounds.
- The model recognizes only the three classes listed above. Other diseases or non-potato images will still be forced into one of them.
- `debug=True` is set in `app.py` for development; turn it off in production.
- Class order in `class_names` (`Early Blight`, `Late Blight`, `Healthy`) must match the label encoding used during training.

## Future Improvements

- Add more disease classes and crops
- Validate that the uploaded image is actually a leaf
- Sanitize filenames / use unique names for uploads
- Add treatment and prevention suggestions for each disease
- Provide a REST API endpoint for mobile apps


