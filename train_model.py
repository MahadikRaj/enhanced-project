import tensorflow as tf
import numpy as np
import os

def train_and_save():
    print("--- Loading MNIST Dataset ---")
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize the data
    x_train = tf.keras.utils.normalize(x_train, axis=1)
    x_test = tf.keras.utils.normalize(x_test, axis=1)

    print("--- Building CNN Model ---")
    model = tf.keras.models.Sequential([
        # Input Layer: Reshape to (28, 28, 1) for CNN
        tf.keras.layers.Reshape((28, 28, 1), input_shape=(28, 28)), 
        
        # Convolutional Block 1
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        # Convolutional Block 2
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        # Flatten and Dense Layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])

    print("--- Starting Training (10 Epochs) ---")
    model.fit(x_train, y_train, epochs=10) 

    # Save the model
    model_filename = 'handwritten.keras'
    model.save(model_filename)
    print(f"✅ Model saved successfully as '{model_filename}'")

if __name__ == "__main__":
    train_and_save()