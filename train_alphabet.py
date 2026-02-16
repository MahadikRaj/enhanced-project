import tensorflow as tf
import numpy as np
import scipy.io as sio
import os

# --- Configuration ---
MAT_FILE_NAME = 'emnist-letters.mat'  # CHECK THIS NAME!

def load_emnist_from_mat(mat_file_path):
    print(f"--- Loading data from {mat_file_path} ---")
    
    # Load the MATLAB file
    try:
        mat = sio.loadmat(mat_file_path)
    except FileNotFoundError:
        print(f"❌ Error: File '{mat_file_path}' not found.")
        print("Please put the .mat file in the same folder as this script.")
        exit()

    # The EMNIST .mat file has a specific nested structure:
    # dataset -> train -> images / labels
    data = mat['dataset']
    
    # Extract Training Data
    x_train = data['train'][0, 0]['images'][0, 0]
    y_train = data['train'][0, 0]['labels'][0, 0]
    
    # Extract Testing Data
    x_test = data['test'][0, 0]['images'][0, 0]
    y_test = data['test'][0, 0]['labels'][0, 0]

    return (x_train, y_train), (x_test, y_test)

def train_and_save_alphabets():
    # 1. Load Data
    (x_train, y_train), (x_test, y_test) = load_emnist_from_mat(MAT_FILE_NAME)

    # 2. Preprocessing
    # Normalize pixel values (0-255 -> 0-1)
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Reshape: The .mat images are flattened (784 pixels), we need 28x28
    x_train = x_train.reshape(x_train.shape[0], 28, 28)
    x_test = x_test.reshape(x_test.shape[0], 28, 28)

    # --- CRITICAL ROTATION FIX ---
    # EMNIST images in .mat files are rotated 90 degrees and flipped.
    # We fix this so the AI learns upright letters.
    x_train = np.transpose(x_train, (0, 2, 1))
    x_test = np.transpose(x_test, (0, 2, 1))

    # Add channel dimension for CNN (N, 28, 28, 1)
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
    x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)

    # Fix Labels: 1-26 -> 0-25
    y_train = y_train - 1
    y_test = y_test - 1

    print(f"Training on {len(x_train)} images...")

    # 3. Build Model (Same architecture as digits)
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(26, activation='softmax') # 26 Output Classes
    ])

    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])

    # 4. Train
    print("--- Starting Training ---")
    model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

    # 5. Save
    model_filename = 'handwritten_az.keras'
    model.save(model_filename)
    print(f"\n✅ Alphabet Model saved successfully as '{model_filename}'")

if __name__ == "__main__":
    train_and_save_alphabets()