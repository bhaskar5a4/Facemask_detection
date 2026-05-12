# 🎭 MaskGuard AI — Real-Time Face Mask Detection System

A complete face mask detection system using CNN deep learning, OpenCV, and Flask with a premium web dashboard.

## ✨ Features
- **3-Class Detection**: Mask ✅ | No Mask ❌ | Incorrect Mask ⚠️
- **Real-Time Webcam**: Uses your system camera for live detection
- **Multi-Camera Support**: Add USB/IP cameras in a grid layout
- **Violation Reports**: Daily/weekly reports with CSV export
- **Mobile Dashboard**: Responsive PWA design
- **Premium UI**: Glassmorphism dark theme with Chart.js analytics

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset
```bash
python generate_dataset.py
```

### 3. Train the CNN Model
```bash
python train_model.py
```

### 4. Run the Web App
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

## 🛠️ Tech Stack
- Python, TensorFlow/Keras, OpenCV, Flask, Chart.js, NumPy, Matplotlib

## 📁 Project Structure
```
Facemask/
├── app.py                  # Flask web application
├── camera.py               # Multi-camera detection engine
├── violation_tracker.py    # Violation counting & reports
├── train_model.py          # CNN model training
├── generate_dataset.py     # Dataset generator
├── templates/              # HTML pages (5 pages)
├── static/                 # CSS, JS, images
├── models/                 # Trained model (.h5)
├── dataset/                # Training images (3 classes)
└── reports/                # Daily violation reports
```
