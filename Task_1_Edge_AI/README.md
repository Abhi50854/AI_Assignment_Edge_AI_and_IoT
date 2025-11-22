# Task 1: Edge AI Prototype - Recyclable Item Classification

## Overview
This project demonstrates Edge AI by training a lightweight image classification model to recognize recyclable items. The model is optimized using TensorFlow Lite for deployment on edge devices like Raspberry Pi.

## Project Structure
```
Task_1_Edge_AI/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── src/
│   ├── train_model.py           # Train the classification model
│   ├── convert_to_tflite.py     # Convert to TensorFlow Lite
│   └── test_inference.py        # Test TFLite inference
├── models/                      # Saved models (generated)
└── report.md                    # Deployment report with metrics
```

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Model
```bash
python src/train_model.py
```

### 2. Convert to TensorFlow Lite
```bash
python src/convert_to_tflite.py
```

### 3. Test Inference
```bash
python src/test_inference.py
```

## Edge AI Benefits

### Real-Time Processing
- **Low Latency**: On-device inference eliminates network delays
- **Privacy**: Data processed locally, no cloud transmission required
- **Reliability**: Works offline without internet connectivity

### Resource Efficiency
- **Reduced Bandwidth**: No continuous data streaming to cloud
- **Lower Power Consumption**: Optimized for embedded devices
- **Cost-Effective**: Minimal cloud infrastructure costs

See `report.md` for detailed accuracy metrics and deployment steps.
