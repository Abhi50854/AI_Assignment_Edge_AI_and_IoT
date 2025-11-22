"""
IoT Sensor Data Simulation for Smart Agriculture

This script simulates various agricultural IoT sensors:
- Soil moisture
- Temperature (ambient and soil)
- Humidity
- pH levels
- Light intensity
- NPK (Nitrogen, Phosphorus, Potassium) levels
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)

# Configuration
NUM_DAYS = 365  # Simulate one year of data
READINGS_PER_DAY = 24  # Hourly readings
DATA_DIR = "data"

# Sensor ranges and patterns
SENSOR_CONFIG = {
    'soil_moisture': {'min': 15, 'max': 60, 'optimal': 35, 'unit': '%'},
    'soil_temp': {'min': 15, 'max': 35, 'optimal': 25, 'unit': '°C'},
    'air_temp': {'min': 10, 'max': 40, 'optimal': 25, 'unit': '°C'},
    'humidity': {'min': 30, 'max': 90, 'optimal': 65, 'unit': '%'},
    'ph': {'min': 5.5, 'max': 8.0, 'optimal': 6.5, 'unit': 'pH'},
    'light': {'min': 0, 'max': 100000, 'optimal': 50000, 'unit': 'lux'},
    'nitrogen': {'min': 20, 'max': 80, 'optimal': 50, 'unit': 'mg/kg'},
    'phosphorus': {'min': 10, 'max': 60, 'optimal': 35, 'unit': 'mg/kg'},
    'potassium': {'min': 100, 'max': 400, 'optimal': 250, 'unit': 'mg/kg'},
}


def generate_daily_pattern(hour):
    """
    Generate daily patterns for temperature and light.
    
    Args:
        hour: Hour of day (0-23)
    
    Returns:
        pattern_value: Value between 0 and 1
    """
    # Peak at noon (hour 12), minimum at midnight
    return 0.5 + 0.5 * np.sin((hour - 6) * np.pi / 12)


def generate_seasonal_pattern(day):
    """
    Generate seasonal patterns for temperature.
    
    Args:
        day: Day of year (0-364)
    
    Returns:
        pattern_value: Value between 0 and 1
    """
    # Peak in summer (day 180), minimum in winter (day 0/365)
    return 0.5 + 0.5 * np.sin((day - 90) * 2 * np.pi / 365)


def simulate_sensor_data():
    """
    Generate synthetic IoT sensor data for smart agriculture.
    
    Returns:
        df: DataFrame with sensor readings
    """
    print(f"Generating {NUM_DAYS} days of sensor data...")
    
    # Initialize data storage
    data = {
        'timestamp': [],
        'soil_moisture': [],
        'soil_temp': [],
        'air_temp': [],
        'humidity': [],
        'ph': [],
        'light': [],
        'nitrogen': [],
        'phosphorus': [],
        'potassium': [],
        'rainfall': [],
    }
    
    # Generate data
    start_date = datetime(2024, 1, 1)
    
    for day in range(NUM_DAYS):
        current_date = start_date + timedelta(days=day)
        seasonal_factor = generate_seasonal_pattern(day)
        
        for hour in range(READINGS_PER_DAY):
            timestamp = current_date + timedelta(hours=hour)
            daily_factor = generate_daily_pattern(hour)
            
            # Soil moisture (decreases during day, increases with rain)
            rain_event = np.random.random() < 0.1  # 10% chance of rain
            rainfall = np.random.uniform(0, 20) if rain_event else 0
            moisture_base = SENSOR_CONFIG['soil_moisture']['optimal']
            moisture_variation = 15 * (1 - daily_factor) + (rainfall * 0.5)
            soil_moisture = moisture_base + moisture_variation + np.random.normal(0, 2)
            soil_moisture = np.clip(soil_moisture, 
                                   SENSOR_CONFIG['soil_moisture']['min'],
                                   SENSOR_CONFIG['soil_moisture']['max'])
            
            # Air temperature (daily + seasonal patterns)
            temp_range = SENSOR_CONFIG['air_temp']['max'] - SENSOR_CONFIG['air_temp']['min']
            air_temp = (SENSOR_CONFIG['air_temp']['min'] + 
                       temp_range * daily_factor * 0.6 + 
                       temp_range * seasonal_factor * 0.4 + 
                       np.random.normal(0, 1.5))
            air_temp = np.clip(air_temp,
                              SENSOR_CONFIG['air_temp']['min'],
                              SENSOR_CONFIG['air_temp']['max'])
            
            # Soil temperature (follows air temp with lag)
            soil_temp = air_temp * 0.9 + np.random.normal(0, 1)
            soil_temp = np.clip(soil_temp,
                               SENSOR_CONFIG['soil_temp']['min'],
                               SENSOR_CONFIG['soil_temp']['max'])
            
            # Humidity (inverse of temperature)
            humidity_base = SENSOR_CONFIG['humidity']['optimal']
            humidity = humidity_base + 20 * (1 - daily_factor) + np.random.normal(0, 5)
            if rain_event:
                humidity += 15
            humidity = np.clip(humidity,
                              SENSOR_CONFIG['humidity']['min'],
                              SENSOR_CONFIG['humidity']['max'])
            
            # pH (relatively stable with slow drift)
            ph = SENSOR_CONFIG['ph']['optimal'] + np.random.normal(0, 0.3)
            ph = np.clip(ph, SENSOR_CONFIG['ph']['min'], SENSOR_CONFIG['ph']['max'])
            
            # Light intensity (follows daily pattern, zero at night)
            if 6 <= hour <= 18:  # Daylight hours
                light = SENSOR_CONFIG['light']['max'] * daily_factor + np.random.normal(0, 5000)
            else:
                light = np.random.uniform(0, 100)  # Minimal light at night
            light = np.clip(light, SENSOR_CONFIG['light']['min'], SENSOR_CONFIG['light']['max'])
            
            # NPK levels (slowly depleting, replenished periodically)
            # Simulate fertilization every 30 days
            fertilization = (day % 30) == 0
            
            nitrogen = SENSOR_CONFIG['nitrogen']['optimal']
            if fertilization:
                nitrogen += 20
            else:
                nitrogen -= (day % 30) * 0.5
            nitrogen += np.random.normal(0, 3)
            nitrogen = np.clip(nitrogen, SENSOR_CONFIG['nitrogen']['min'], SENSOR_CONFIG['nitrogen']['max'])
            
            phosphorus = SENSOR_CONFIG['phosphorus']['optimal']
            if fertilization:
                phosphorus += 15
            else:
                phosphorus -= (day % 30) * 0.3
            phosphorus += np.random.normal(0, 2)
            phosphorus = np.clip(phosphorus, SENSOR_CONFIG['phosphorus']['min'], SENSOR_CONFIG['phosphorus']['max'])
            
            potassium = SENSOR_CONFIG['potassium']['optimal']
            if fertilization:
                potassium += 80
            else:
                potassium -= (day % 30) * 2
            potassium += np.random.normal(0, 10)
            potassium = np.clip(potassium, SENSOR_CONFIG['potassium']['min'], SENSOR_CONFIG['potassium']['max'])
            
            # Store data
            data['timestamp'].append(timestamp)
            data['soil_moisture'].append(round(soil_moisture, 2))
            data['soil_temp'].append(round(soil_temp, 2))
            data['air_temp'].append(round(air_temp, 2))
            data['humidity'].append(round(humidity, 2))
            data['ph'].append(round(ph, 2))
            data['light'].append(round(light, 0))
            data['nitrogen'].append(round(nitrogen, 2))
            data['phosphorus'].append(round(phosphorus, 2))
            data['potassium'].append(round(potassium, 2))
            data['rainfall'].append(round(rainfall, 2))
        
        if (day + 1) % 50 == 0:
            print(f"  Generated {day + 1}/{NUM_DAYS} days")
    
    # Create DataFrame
    df = pd.DataFrame(data)
    print(f"\nGenerated {len(df)} sensor readings")
    
    return df


def plot_sensor_overview(df, save_path='data/sensor_overview.png'):
    """
    Create overview plots of sensor data.
    
    Args:
        df: DataFrame with sensor data
        save_path: Path to save the plot
    """
    print("\nCreating sensor overview plots...")
    
    # Sample data for visualization (1 week)
    df_week = df.iloc[:168]  # First week
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    fig.suptitle('IoT Sensor Data Overview (First Week)', fontsize=16, fontweight='bold')
    
    sensors = [
        ('soil_moisture', 'Soil Moisture (%)', axes[0, 0]),
        ('air_temp', 'Air Temperature (°C)', axes[0, 1]),
        ('soil_temp', 'Soil Temperature (°C)', axes[0, 2]),
        ('humidity', 'Humidity (%)', axes[1, 0]),
        ('ph', 'pH Level', axes[1, 1]),
        ('light', 'Light Intensity (lux)', axes[1, 2]),
        ('nitrogen', 'Nitrogen (mg/kg)', axes[2, 0]),
        ('phosphorus', 'Phosphorus (mg/kg)', axes[2, 1]),
        ('potassium', 'Potassium (mg/kg)', axes[2, 2]),
    ]
    
    for sensor, title, ax in sensors:
        ax.plot(df_week['timestamp'], df_week[sensor], linewidth=1.5)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Time')
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Sensor overview saved to {save_path}")
    plt.close()


def plot_correlation_matrix(df, save_path='data/correlation_matrix.png'):
    """
    Create correlation matrix of sensor data.
    
    Args:
        df: DataFrame with sensor data
        save_path: Path to save the plot
    """
    print("Creating correlation matrix...")
    
    # Select numeric columns
    numeric_cols = ['soil_moisture', 'soil_temp', 'air_temp', 'humidity', 
                   'ph', 'light', 'nitrogen', 'phosphorus', 'potassium', 'rainfall']
    
    # Calculate correlation
    corr = df[numeric_cols].corr()
    
    # Plot
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Sensor Data Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Correlation matrix saved to {save_path}")
    plt.close()


def main():
    """Main simulation pipeline."""
    
    # Create data directory
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print("="*60)
    print("IoT SENSOR DATA SIMULATION")
    print("="*60)
    
    # Generate sensor data
    df = simulate_sensor_data()
    
    # Save to CSV
    csv_path = os.path.join(DATA_DIR, "sensor_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSensor data saved to {csv_path}")
    
    # Display statistics
    print("\n" + "="*60)
    print("DATA STATISTICS")
    print("="*60)
    print(df.describe())
    
    # Create visualizations
    plot_sensor_overview(df)
    plot_correlation_matrix(df)
    
    print("\n✓ Simulation complete!")
    print(f"\nGenerated files:")
    print(f"  - {csv_path}")
    print(f"  - {DATA_DIR}/sensor_overview.png")
    print(f"  - {DATA_DIR}/correlation_matrix.png")


if __name__ == "__main__":
    main()
