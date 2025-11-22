"""
Convert trained Keras model to TensorFlow Lite format for edge deployment.

This script performs:
1. Model loading
2. TFLite conversion with optimization
3. Model size comparison
"""

import os
import tensorflow as tf
import numpy as np

# Paths
MODEL_PATH = "models/recyclable_classifier.h5"
TFLITE_PATH = "models/recyclable_classifier.tflite"
TFLITE_QUANT_PATH = "models/recyclable_classifier_quantized.tflite"


def convert_to_tflite(model_path, output_path, quantize=False):
    """
    Convert Keras model to TensorFlow Lite format.
    
    Args:
        model_path: Path to the Keras model (.h5)
        output_path: Path to save the TFLite model
        quantize: Apply quantization for further optimization
    
    Returns:
        tflite_model: Converted TFLite model bytes
    """
    print(f"\nConverting model: {model_path}")
    print(f"Output: {output_path}")
    print(f"Quantization: {'Enabled' if quantize else 'Disabled'}")
    
    # Load the Keras model
    model = tf.keras.models.load_model(model_path)
    
    # Create TFLite converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    if quantize:
        # Apply dynamic range quantization
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        print("Applying dynamic range quantization...")
    
    # Convert the model
    tflite_model = converter.convert()
    
    # Save the model
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    # Get file size
    file_size = os.path.getsize(output_path)
    print(f"✓ Conversion successful!")
    print(f"  Model size: {file_size / 1024:.2f} KB ({file_size / (1024*1024):.2f} MB)")
    
    return tflite_model


def compare_models(keras_path, tflite_path, tflite_quant_path):
    """
    Compare sizes of Keras and TFLite models.
    
    Args:
        keras_path: Path to Keras model
        tflite_path: Path to TFLite model
        tflite_quant_path: Path to quantized TFLite model
    """
    print("\n" + "="*60)
    print("MODEL SIZE COMPARISON")
    print("="*60)
    
    keras_size = os.path.getsize(keras_path)
    tflite_size = os.path.getsize(tflite_path)
    tflite_quant_size = os.path.getsize(tflite_quant_path)
    
    print(f"Original Keras Model:      {keras_size / (1024*1024):.2f} MB")
    print(f"TFLite Model:              {tflite_size / (1024*1024):.2f} MB")
    print(f"TFLite Quantized Model:    {tflite_quant_size / (1024*1024):.2f} MB")
    
    print(f"\nSize Reduction (TFLite):           {(1 - tflite_size/keras_size)*100:.1f}%")
    print(f"Size Reduction (Quantized):        {(1 - tflite_quant_size/keras_size)*100:.1f}%")
    print("="*60)


def verify_tflite_model(tflite_path):
    """
    Verify the TFLite model by running a test inference.
    
    Args:
        tflite_path: Path to the TFLite model
    """
    print(f"\nVerifying TFLite model: {tflite_path}")
    
    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print("\nModel Input Details:")
    print(f"  Shape: {input_details[0]['shape']}")
    print(f"  Type: {input_details[0]['dtype']}")
    
    print("\nModel Output Details:")
    print(f"  Shape: {output_details[0]['shape']}")
    print(f"  Type: {output_details[0]['dtype']}")
    
    # Run a test inference with random input
    input_shape = input_details[0]['shape']
    test_input = np.random.rand(*input_shape).astype(np.float32)
    
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    
    output_data = interpreter.get_tensor(output_details[0]['index'])
    print(f"\nTest inference successful!")
    print(f"  Output shape: {output_data.shape}")
    print(f"  Output sum: {np.sum(output_data):.4f} (should be ~1.0 for softmax)")
    
    print("✓ Verification complete!")


def main():
    """Main conversion pipeline."""
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("Please run train_model.py first to train the model.")
        return
    
    print("="*60)
    print("TENSORFLOW LITE CONVERSION")
    print("="*60)
    
    # Convert to TFLite (standard)
    convert_to_tflite(MODEL_PATH, TFLITE_PATH, quantize=False)
    
    # Convert to TFLite (quantized)
    convert_to_tflite(MODEL_PATH, TFLITE_QUANT_PATH, quantize=True)
    
    # Compare model sizes
    compare_models(MODEL_PATH, TFLITE_PATH, TFLITE_QUANT_PATH)
    
    # Verify the quantized model
    verify_tflite_model(TFLITE_QUANT_PATH)
    
    print("\n✓ All conversions complete!")
    print(f"\nRecommended for deployment: {TFLITE_QUANT_PATH}")


if __name__ == "__main__":
    main()
