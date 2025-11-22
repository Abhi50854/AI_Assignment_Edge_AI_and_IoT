# Task 2: AI-Driven IoT Smart Agriculture System

## Overview
This project designs a smart agriculture simulation system that integrates IoT sensors with AI-powered crop yield prediction. The system demonstrates how sensor data can be processed by machine learning models to optimize farming operations.

## Project Structure
```
Task_2_IoT_Agriculture/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── docs/
│   ├── system_design.md        # Architecture and design
│   └── data_flow_diagram.png   # Visual data flow
├── src/
│   ├── sensor_simulation.py    # Simulate IoT sensor data
│   ├── crop_yield_model.py     # AI model for yield prediction
│   └── iot_dashboard.py        # Visualization dashboard
└── data/                        # Generated sensor data
```

## System Components

### IoT Sensors
1. **Soil Moisture Sensor** - Monitors soil water content
2. **Temperature Sensor** - Ambient and soil temperature
3. **Humidity Sensor** - Air humidity levels
4. **pH Sensor** - Soil acidity/alkalinity
5. **Light Sensor** - Sunlight exposure
6. **NPK Sensor** - Nitrogen, Phosphorus, Potassium levels

### AI Model
- **Type**: Regression model (Random Forest, Neural Network)
- **Input**: Sensor readings + historical data
- **Output**: Predicted crop yield (kg/hectare)

## Setup

1. Create virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Simulate Sensor Data
```bash
python src/sensor_simulation.py
```

### 2. Train Yield Prediction Model
```bash
python src/crop_yield_model.py
```

### 3. Run Dashboard
```bash
python src/iot_dashboard.py
```

## Key Features

- **Real-time Monitoring**: Continuous sensor data collection
- **Predictive Analytics**: AI-driven yield forecasting
- **Automated Alerts**: Notifications for anomalous conditions
- **Data Visualization**: Interactive dashboard for farmers
- **Resource Optimization**: Irrigation and fertilization recommendations

See `docs/system_design.md` for detailed architecture.
