import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# --- Configuration ---
MODEL_FILENAME = 'handwritten.keras'
CANVAS_SIZE = 500

# --- Load the Model Safely ---
if not os.path.exists(MODEL_FILENAME):
    print(f"❌ Error: Model file '{MODEL_FILENAME}' not found!")
    print("Please run 'train_model.py' first to generate the model.")
    exit()

print(f"--- Loading Model: {MODEL_FILENAME} ---")
try:
    model = load_model(MODEL_FILENAME)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# --- Global Variables for Drawing ---
canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 1), dtype=np.uint8) 
drawing = False 
last_x, last_y = -1, -1 

def draw_doodle(event, x, y, flags, param):
    global drawing, last_x, last_y, canvas

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        last_x, last_y = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            # Draw on the canvas
            cv2.line(canvas, (last_x, last_y), (x, y), 255, 30) 
            last_x, last_y = x, y 

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        last_x, last_y = -1, -1

    elif event == cv2.EVENT_RBUTTONDOWN:
        predict_digit()

def predict_digit():
    global canvas, model
    
    # 1. Preprocessing
    _, thresh = cv2.threshold(canvas.copy(), 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        print("⚠️ Canvas is empty. Draw a digit first!")
        return 
        
    # Find the largest contour (the digit)
    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    
    # Crop and Center
    cropped = canvas[y:y+h, x:x+w]
    side = max(w, h)
    square_size = int(side * 1.2)
    if square_size < 28: square_size = 28 
    
    square_img = np.zeros((square_size, square_size), dtype=np.uint8)
    x_off = (square_size - w) // 2
    y_off = (square_size - h) // 2
    square_img[y_off:y_off+h, x_off:x_off+w] = cropped
    
    # Resize to 28x28 and Normalize
    img_28 = cv2.resize(square_img, (28, 28), interpolation=cv2.INTER_AREA)
    img_input = img_28.astype('float32') / 255.0
    img_input = np.expand_dims(img_input, axis=0) # Shape: (1, 28, 28)

    # 2. Prediction
    prediction = model.predict(img_input, verbose=0)
    digit = np.argmax(prediction)
    conf = np.max(prediction) * 100

    print(f"🎯 Prediction: {digit} (Confidence: {conf:.1f}%)")
    
    # Optional: Clear after prediction
    # canvas[:] = 0 

def main():
    print("--- Doodle Predictor Started ---")
    cv2.namedWindow('Doodle Predictor')
    cv2.setMouseCallback('Doodle Predictor', draw_doodle)
    
    while True:
        # Create a visual interface
        display = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        
        # Add instructional text
        cv2.putText(display, "L-Click: Draw | R-Click: Predict", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        cv2.putText(display, "'c': Clear | 'q': Quit", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

        cv2.imshow('Doodle Predictor', display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27: # Quit
            break
        elif key == ord('c'): # Clear
            canvas[:] = 0 
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()