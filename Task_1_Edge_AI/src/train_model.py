"""
Train a lightweight image classification model for recyclable item recognition.

This script creates and trains a CNN model to classify recyclable items into categories:
- Plastic
- Glass
- Metal
- Paper
- Cardboard
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Constants
IMG_SIZE = 96
NUM_CLASSES = 5
BATCH_SIZE = 32
EPOCHS = 20
MODEL_DIR = "models"

# Category labels
CATEGORIES = ["Plastic", "Glass", "Metal", "Paper", "Cardboard"]


def generate_synthetic_dataset(num_samples=1000):
    """
    Generate a synthetic dataset for demonstration.
    In a real scenario, you would load actual images.
    
    Args:
        num_samples: Number of samples to generate per class
    
    Returns:
        X: Images array (N, 96, 96, 3)
        y: Labels array (N,)
    """
    print(f"Generating synthetic dataset with {num_samples} samples per class...")
    
    X = []
    y = []
    
    for class_idx in range(NUM_CLASSES):
        for _ in range(num_samples):
            # Create synthetic image with some patterns
            img = np.random.rand(IMG_SIZE, IMG_SIZE, 3) * 0.3
            
            # Add class-specific patterns
            if class_idx == 0:  # Plastic - add circular patterns
                center = IMG_SIZE // 2
                for i in range(IMG_SIZE):
                    for j in range(IMG_SIZE):
                        dist = np.sqrt((i - center)**2 + (j - center)**2)
                        if dist < IMG_SIZE // 3:
                            img[i, j] += [0.3, 0.0, 0.0]
            elif class_idx == 1:  # Glass - add smooth gradients
                for i in range(IMG_SIZE):
                    img[i, :] += i / IMG_SIZE * 0.3
            elif class_idx == 2:  # Metal - add grid pattern
                img[::8, :] += 0.3
                img[:, ::8] += 0.3
            elif class_idx == 3:  # Paper - add texture
                img += np.random.rand(IMG_SIZE, IMG_SIZE, 3) * 0.4
            else:  # Cardboard - add horizontal lines
                img[::4, :] += 0.3
            
            img = np.clip(img, 0, 1)
            X.append(img)
            y.append(class_idx)
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    
    # Shuffle the dataset
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    return X, y


def create_model():
    """
    Create a lightweight CNN model optimized for edge deployment.
    
    Returns:
        model: Compiled Keras model
    """
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        
        # Conv Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Conv Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Conv Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Dense layers
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def plot_training_history(history, save_path='models/training_history.png'):
    """
    Plot and save training history.
    
    Args:
        history: Keras training history object
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")
    plt.close()


def main():
    """Main training pipeline."""
    
    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Generate dataset
    X, y = generate_synthetic_dataset(num_samples=1000)
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Create model
    print("\nCreating model...")
    model = create_model()
    model.summary()
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    
    # Save model
    model_path = os.path.join(MODEL_DIR, "recyclable_classifier.h5")
    model.save(model_path)
    print(f"\nModel saved to {model_path}")
    
    # Plot training history
    plot_training_history(history)
    
    # Save training metrics
    metrics_path = os.path.join(MODEL_DIR, "training_metrics.txt")
    with open(metrics_path, 'w') as f:
        f.write(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}\n")
        f.write(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"\nModel Parameters: {model.count_params():,}\n")
    
    print(f"Training metrics saved to {metrics_path}")
    print("\n✓ Training complete!")


if __name__ == "__main__":
    main()
