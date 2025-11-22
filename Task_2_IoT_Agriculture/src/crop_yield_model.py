"""
AI Model for Crop Yield Prediction

This script trains a machine learning model to predict crop yields based on:
- Soil moisture, temperature, and pH
- Air temperature and humidity
- Light exposure
- NPK nutrient levels
- Rainfall data
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Set random seed
np.random.seed(42)

# Configuration
DATA_PATH = "data/sensor_data.csv"
MODEL_DIR = "models"


def load_and_prepare_data(data_path):
    """
    Load sensor data and prepare features for crop yield prediction.
    
    Args:
        data_path: Path to sensor data CSV
    
    Returns:
        df: Prepared DataFrame with features and target
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Extract temporal features
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    df['month'] = df['timestamp'].dt.month
    df['hour'] = df['timestamp'].dt.hour
    
    # Calculate aggregate features (daily averages)
    print("Calculating daily aggregates...")
    daily_features = df.groupby(df['timestamp'].dt.date).agg({
        'soil_moisture': ['mean', 'std', 'min', 'max'],
        'soil_temp': ['mean', 'std'],
        'air_temp': ['mean', 'std', 'min', 'max'],
        'humidity': ['mean', 'std'],
        'ph': ['mean', 'std'],
        'light': ['sum', 'mean'],  # Total and average light
        'nitrogen': ['mean'],
        'phosphorus': ['mean'],
        'potassium': ['mean'],
        'rainfall': ['sum'],  # Total rainfall per day
    }).reset_index()
    
    # Flatten column names
    daily_features.columns = ['_'.join(col).strip('_') for col in daily_features.columns.values]
    daily_features.rename(columns={'timestamp': 'date'}, inplace=True)
    
    # Simulate crop yield based on environmental factors
    print("Simulating crop yields...")
    daily_features['crop_yield'] = calculate_crop_yield(daily_features)
    
    print(f"Prepared {len(daily_features)} daily records")
    return daily_features


def calculate_crop_yield(df):
    """
    Simulate realistic crop yield based on environmental factors.
    
    This function creates a synthetic target variable that:
    - Increases with optimal soil moisture (30-40%)
    - Increases with optimal temperature (20-28°C)
    - Increases with balanced NPK levels
    - Decreases with extreme pH
    - Increases with adequate light exposure
    
    Args:
        df: DataFrame with daily aggregated features
    
    Returns:
        yield_values: Array of crop yields (kg/hectare)
    """
    base_yield = 5000  # Base yield in kg/hectare
    
    # Soil moisture impact (optimal: 30-40%)
    moisture_score = 1 - np.abs(df['soil_moisture_mean'] - 35) / 35
    moisture_score = np.clip(moisture_score, 0, 1)
    
    # Temperature impact (optimal: 20-28°C)
    temp_optimal = 24
    temp_score = 1 - np.abs(df['air_temp_mean'] - temp_optimal) / 20
    temp_score = np.clip(temp_score, 0, 1)
    
    # pH impact (optimal: 6.0-7.0)
    ph_optimal = 6.5
    ph_score = 1 - np.abs(df['ph_mean'] - ph_optimal) / 2
    ph_score = np.clip(ph_score, 0, 1)
    
    # NPK impact (higher is better, up to a point)
    npk_score = (
        np.clip(df['nitrogen_mean'] / 60, 0, 1) * 0.4 +
        np.clip(df['phosphorus_mean'] / 40, 0, 1) * 0.3 +
        np.clip(df['potassium_mean'] / 300, 0, 1) * 0.3
    )
    
    # Light impact (more light = better, up to saturation)
    light_score = np.clip(df['light_sum'] / 1000000, 0, 1)
    
    # Rainfall impact (moderate is good, too much or too little is bad)
    rainfall_optimal = 5  # mm per day
    rainfall_score = 1 - np.abs(df['rainfall_sum'] - rainfall_optimal) / 20
    rainfall_score = np.clip(rainfall_score, 0, 1)
    
    # Combine factors with weights
    yield_multiplier = (
        moisture_score * 0.25 +
        temp_score * 0.20 +
        ph_score * 0.15 +
        npk_score * 0.25 +
        light_score * 0.10 +
        rainfall_score * 0.05
    )
    
    # Calculate final yield with some random variation
    crop_yield = base_yield * yield_multiplier + np.random.normal(0, 200, len(df))
    crop_yield = np.clip(crop_yield, 1000, 8000)  # Realistic range
    
    return crop_yield


def train_model(X_train, y_train, X_test, y_test):
    """
    Train and evaluate crop yield prediction models.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
    
    Returns:
        best_model: Trained model with best performance
        scaler: Fitted StandardScaler
    """
    print("\nTraining models...")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple models
    models = {
        'Random Forest': RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=100,
            max_depth=10,
            learning_rate=0.1,
            random_state=42
        )
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n  Training {name}...")
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        
        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred
        }
        
        print(f"    RMSE: {rmse:.2f} kg/hectare")
        print(f"    MAE:  {mae:.2f} kg/hectare")
        print(f"    R² Score: {r2:.4f}")
    
    # Select best model (highest R²)
    best_name = max(results, key=lambda x: results[x]['r2'])
    print(f"\n  ✓ Best model: {best_name}")
    
    return results[best_name]['model'], scaler, results


def plot_feature_importance(model, feature_names, save_path='models/feature_importance.png'):
    """
    Plot feature importance from Random Forest model.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        save_path: Path to save the plot
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]  # Top 15 features
        
        plt.figure(figsize=(10, 8))
        plt.title('Top 15 Most Important Features for Crop Yield Prediction', 
                 fontsize=14, fontweight='bold')
        plt.barh(range(len(indices)), importances[indices], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")
        plt.close()


def plot_predictions(y_test, y_pred, save_path='models/prediction_results.png'):
    """
    Plot actual vs predicted yields.
    
    Args:
        y_test: Actual yields
        y_pred: Predicted yields
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Scatter plot
    ax1.scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    ax1.set_xlabel('Actual Yield (kg/hectare)', fontsize=12)
    ax1.set_ylabel('Predicted Yield (kg/hectare)', fontsize=12)
    ax1.set_title('Actual vs Predicted Crop Yield', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residual plot
    residuals = y_test - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel('Predicted Yield (kg/hectare)', fontsize=12)
    ax2.set_ylabel('Residuals (kg/hectare)', fontsize=12)
    ax2.set_title('Residual Plot', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Prediction plots saved to {save_path}")
    plt.close()


def main():
    """Main training pipeline."""
    
    # Check if data exists
    if not os.path.exists(DATA_PATH):
        print(f"Error: Sensor data not found at {DATA_PATH}")
        print("Please run sensor_simulation.py first.")
        return
    
    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    print("="*60)
    print("CROP YIELD PREDICTION MODEL TRAINING")
    print("="*60)
    
    # Load and prepare data
    df = load_and_prepare_data(DATA_PATH)
    
    # Select features and target
    feature_cols = [col for col in df.columns if col not in ['date', 'crop_yield']]
    X = df[feature_cols]
    y = df['crop_yield']
    
    print(f"\nFeatures: {len(feature_cols)}")
    print(f"Samples: {len(df)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Train model
    model, scaler, results = train_model(X_train, y_train, X_test, y_test)
    
    # Get best results
    best_result = max(results.values(), key=lambda x: x['r2'])
    
    # Save model and scaler
    model_path = os.path.join(MODEL_DIR, "crop_yield_model.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    
    print(f"\n✓ Model saved to {model_path}")
    print(f"✓ Scaler saved to {scaler_path}")
    
    # Plot feature importance
    plot_feature_importance(model, feature_cols)
    
    # Plot predictions
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    plot_predictions(y_test, y_pred)
    
    # Save metrics
    metrics_path = os.path.join(MODEL_DIR, "model_metrics.txt")
    with open(metrics_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("CROP YIELD PREDICTION MODEL METRICS\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model Type: Random Forest Regressor\n")
        f.write(f"Number of Features: {len(feature_cols)}\n")
        f.write(f"Training Samples: {len(X_train)}\n")
        f.write(f"Test Samples: {len(X_test)}\n\n")
        f.write(f"Test Set Performance:\n")
        f.write(f"  RMSE: {best_result['rmse']:.2f} kg/hectare\n")
        f.write(f"  MAE:  {best_result['mae']:.2f} kg/hectare\n")
        f.write(f"  R² Score: {best_result['r2']:.4f}\n\n")
        f.write(f"Interpretation:\n")
        f.write(f"  - The model explains {best_result['r2']*100:.1f}% of yield variance\n")
        f.write(f"  - Average prediction error: ±{best_result['mae']:.0f} kg/hectare\n")
    
    print(f"\nMetrics saved to {metrics_path}")
    print("\n✓ Training complete!")


if __name__ == "__main__":
    main()
