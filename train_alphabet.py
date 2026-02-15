import tensorflow as tf
import numpy as np
import os
# This library was installed via 'pip install emnist'
from emnist import extract_training_samples, extract_test_samples

def train_and_save_alphabets():
    print("--- Loading EMNIST (Letters) Dataset ---")
    # Load the data (approx 124,000 training images)
    # The 'letters' split merges uppercase and lowercase (e.g., 'a' and 'A' are the same)
    x_train, y_train = extract_training_samples('letters')
    x_test, y_test = extract_test_samples('letters')

    # --- CRITICAL PRE-PROCESSING ---
    # 1. Normalize pixel values to be between 0 and 1
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # 2. Fix Label Mapping
    # EMNIST labels are 1-26 (where 1=A, 26=Z).
    # We shift them to 0-25 (where 0=A, 25=Z) for the AI model.
    y_train = y_train - 1
    y_test = y_test - 1

    # 3. Reshape for CNN
    # EMNIST images are 28x28, we add the channel dimension -> (28, 28, 1)
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
    x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)

    print(f"Training on {len(x_train)} images...")

    # --- Build CNN Model ---
    # We use the EXACT same architecture as the digit model for consistency
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        
        # Output Layer: 26 neurons (one for each letter A-Z)
        tf.keras.layers.Dense(26, activation='softmax')
    ])

    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])

    # --- Train ---
    print("--- Starting Training (This may take a few minutes) ---")
    model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test))

    # --- Save ---
    model_filename = 'handwritten_az.keras'
    model.save(model_filename)
    print(f"\n✅ Alphabet Model saved successfully as '{model_filename}'")

if __name__ == "__main__":
    train_and_save_alphabets()