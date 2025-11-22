"""
Test TensorFlow Lite model inference on sample data.

This script:
1. Loads the TFLite model
2. Runs inference on test samples
3. Measures inference time and accuracy
4. Generates classification report
"""

import os
import time
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Constants
TFLITE_MODEL_PATH = "models/recyclable_classifier_quantized.tflite"
IMG_SIZE = 96
NUM_CLASSES = 5
NUM_TEST_SAMPLES = 100

# Category labels
CATEGORIES = ["Plastic", "Glass", "Metal", "Paper", "Cardboard"]


def generate_test_data(num_samples=NUM_TEST_SAMPLES):
    """
    Generate synthetic test data.
    
    Args:
        num_samples: Number of test samples per class
    
    Returns:
        X_test: Test images
        y_test: Test labels
    """
    print(f"Generating {num_samples} test samples per class...")
    
    X_test = []
    y_test = []
    
    for class_idx in range(NUM_CLASSES):
        for _ in range(num_samples):
            # Create synthetic image with class-specific patterns
            img = np.random.rand(IMG_SIZE, IMG_SIZE, 3) * 0.3
            
            if class_idx == 0:  # Plastic
                center = IMG_SIZE // 2
                for i in range(IMG_SIZE):
                    for j in range(IMG_SIZE):
                        dist = np.sqrt((i - center)**2 + (j - center)**2)
                        if dist < IMG_SIZE // 3:
                            img[i, j] += [0.3, 0.0, 0.0]
            elif class_idx == 1:  # Glass
                for i in range(IMG_SIZE):
                    img[i, :] += i / IMG_SIZE * 0.3
            elif class_idx == 2:  # Metal
                img[::8, :] += 0.3
                img[:, ::8] += 0.3
            elif class_idx == 3:  # Paper
                img += np.random.rand(IMG_SIZE, IMG_SIZE, 3) * 0.4
            else:  # Cardboard
                img[::4, :] += 0.3
            
            img = np.clip(img, 0, 1)
            X_test.append(img)
            y_test.append(class_idx)
    
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int32)
    
    # Shuffle
    indices = np.random.permutation(len(X_test))
    X_test = X_test[indices]
    y_test = y_test[indices]
    
    print(f"Test data shape: X={X_test.shape}, y={y_test.shape}")
    return X_test, y_test


def run_tflite_inference(interpreter, image):
    """
    Run inference on a single image using TFLite interpreter.
    
    Args:
        interpreter: TFLite interpreter
        image: Input image (96, 96, 3)
    
    Returns:
        predictions: Model predictions (5,)
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Prepare input
    input_data = np.expand_dims(image, axis=0).astype(np.float32)
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    # Run inference
    interpreter.invoke()
    
    # Get output
    output_data = interpreter.get_tensor(output_details[0]['index'])
    
    return output_data[0]


def evaluate_model(model_path, X_test, y_test):
    """
    Evaluate TFLite model on test data.
    
    Args:
        model_path: Path to TFLite model
        X_test: Test images
        y_test: Test labels
    
    Returns:
        predictions: Model predictions
        inference_times: List of inference times
    """
    print(f"\nLoading TFLite model: {model_path}")
    
    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    print("Running inference on test samples...")
    
    predictions = []
    inference_times = []
    
    for i, image in enumerate(X_test):
        # Measure inference time
        start_time = time.time()
        output = run_tflite_inference(interpreter, image)
        end_time = time.time()
        
        inference_time = (end_time - start_time) * 1000  # Convert to ms
        inference_times.append(inference_time)
        
        predicted_class = np.argmax(output)
        predictions.append(predicted_class)
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(X_test)} samples")
    
    predictions = np.array(predictions)
    
    return predictions, inference_times


def plot_confusion_matrix(y_true, y_pred, save_path='models/confusion_matrix.png'):
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CATEGORIES,
                yticklabels=CATEGORIES)
    plt.title('Confusion Matrix - Recyclable Item Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_inference_times(inference_times, save_path='models/inference_times.png'):
    """
    Plot inference time distribution.
    
    Args:
        inference_times: List of inference times in ms
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.hist(inference_times, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(np.mean(inference_times), color='r', linestyle='--',
                label=f'Mean: {np.mean(inference_times):.2f} ms')
    plt.axvline(np.median(inference_times), color='g', linestyle='--',
                label=f'Median: {np.median(inference_times):.2f} ms')
    plt.title('TFLite Model Inference Time Distribution')
    plt.xlabel('Inference Time (ms)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Inference time plot saved to {save_path}")
    plt.close()


def main():
    """Main testing pipeline."""
    
    # Check if model exists
    if not os.path.exists(TFLITE_MODEL_PATH):
        print(f"Error: TFLite model not found at {TFLITE_MODEL_PATH}")
        print("Please run convert_to_tflite.py first.")
        return
    
    print("="*60)
    print("TFLITE MODEL INFERENCE TESTING")
    print("="*60)
    
    # Generate test data
    X_test, y_test = generate_test_data(num_samples=NUM_TEST_SAMPLES)
    
    # Run inference and evaluate
    predictions, inference_times = evaluate_model(TFLITE_MODEL_PATH, X_test, y_test)
    
    # Calculate accuracy
    accuracy = np.mean(predictions == y_test)
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nInference Time Statistics:")
    print(f"  Mean:   {np.mean(inference_times):.2f} ms")
    print(f"  Median: {np.median(inference_times):.2f} ms")
    print(f"  Min:    {np.min(inference_times):.2f} ms")
    print(f"  Max:    {np.max(inference_times):.2f} ms")
    print(f"  Std:    {np.std(inference_times):.2f} ms")
    
    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test, predictions, target_names=CATEGORIES))
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, predictions)
    
    # Plot inference times
    plot_inference_times(inference_times)
    
    # Save results to file
    results_path = "models/inference_results.txt"
    with open(results_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("TFLITE MODEL INFERENCE RESULTS\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model: {TFLITE_MODEL_PATH}\n")
        f.write(f"Test Samples: {len(X_test)}\n")
        f.write(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n\n")
        f.write("Inference Time Statistics:\n")
        f.write(f"  Mean:   {np.mean(inference_times):.2f} ms\n")
        f.write(f"  Median: {np.median(inference_times):.2f} ms\n")
        f.write(f"  Min:    {np.min(inference_times):.2f} ms\n")
        f.write(f"  Max:    {np.max(inference_times):.2f} ms\n")
        f.write(f"  Std:    {np.std(inference_times):.2f} ms\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, predictions, target_names=CATEGORIES))
    
    print(f"\nResults saved to {results_path}")
    print("\n✓ Testing complete!")


if __name__ == "__main__":
    main()
