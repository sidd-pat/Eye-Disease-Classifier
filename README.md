# 👁️ Eye Disease Classification using CNN

A deep learning web application that classifies retinal images into 4 categories using a Convolutional Neural Network (CNN), served via a FastAPI backend with a clean drag-and-drop frontend.

---

## 🔍 Detected Conditions

| Class | Description |
|-------|-------------|
| **Cataract** | Clouding of the eye's natural lens |
| **Diabetic Retinopathy** | Retinal damage caused by diabetes |
| **Glaucoma** | Optic nerve damage from elevated eye pressure |
| **Normal** | Healthy retina with no detected condition |

---

## 🗂️ Project Structure

```
Eye-Disease-Classifier/
├── Eye Dataset/              # Training images (not included — see dataset section)
│   ├── cataract/
│   ├── diabetic_retinopathy/
│   ├── glaucoma/
│   └── normal/
├── index.html                # Frontend UI (drag & drop image classifier)
├── main.py                   # FastAPI server + inference logic
├── train.py                  # CNN model training script
├── model.h5                  # Trained model weights (download separately)
└── requirements.txt          # Python dependencies
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/sidd-pat/Eye-Disease-Classifier.git
cd Eye-Disease-Classifier
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the trained model

> 📥 **[Download model.h5 from HuggingFace](https://huggingface.co/siddpatt/Eye-Disease-Classifier/resolve/main/model.h5)**

Place `model.h5` in the root of the project directory.

### 4. Run the application

```bash
python main.py
```

Then open your browser at **[http://localhost:8000](http://localhost:8000)**

The frontend (`index.html`) is served automatically. Upload a retinal image and click **Classify Image** to get a prediction.

---

## 🖥️ Demo

The web UI supports:
- Drag & drop or file browser upload
- Live confidence bar chart for all 4 classes
- Top prediction with confidence score
- Rich terminal logging with inference time

---

## 🏋️ Train the Model Yourself

### 1. Prepare your dataset

Structure your dataset directory like this:

```
Eye Dataset/
├── cataract/
├── diabetic_retinopathy/
├── glaucoma/
└── normal/
```

### 2. Run training

```bash
python train.py
```

This saves the trained model as `first.h5`. Rename it before running the server:

```bash
mv first.h5 model.h5
```

---

## 🧠 Model Architecture

Built with **TensorFlow / Keras**:

- **Input:** 256 × 256 × 3 (RGB)
- **Block 1:** Conv2D(64) → Conv2D(64) → MaxPooling → Dropout(0.2)
- **Block 2:** Conv2D(128) → Conv2D(128) → MaxPooling → Dropout(0.2)
- **Head:** Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(4, Softmax)
- **Optimizer:** Adam
- **Loss:** SparseCategoricalCrossentropy

---

## 🖥️ Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | HTML, CSS, Vanilla JS |
| Backend | FastAPI + Uvicorn |
| ML Framework | TensorFlow / Keras |
| Image Processing | Pillow |
| Terminal Logging | Rich |

---

## 📦 Dependencies

```
fastapi
uvicorn[standard]
tensorflow
pillow
python-multipart
numpy
rich
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## 🔌 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serves the frontend UI |
| `/predict` | POST | Accepts image file, returns prediction |
| `/health` | GET | Returns server and model status |

**Example `/predict` response:**

```json
{
  "prediction": "glaucoma",
  "confidence": 94.3,
  "top3": [
    { "class": "glaucoma", "confidence": 94.3 },
    { "class": "normal", "confidence": 3.8 },
    { "class": "cataract", "confidence": 1.9 }
  ]
}
```
