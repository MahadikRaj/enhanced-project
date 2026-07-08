import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import string

# --- Configuration ---
MODEL_DIGITS = 'handwritten.keras'
MODEL_LETTERS = 'handwritten_az.keras'
CANVAS_SIZE = 500

# --- Global State ---
model = None
mode_label = ""
class_mapping = {} 

canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 1), dtype=np.uint8) 
drawing = False 
last_x, last_y = -1, -1 

# Variables to display result on the bottom panel
last_prediction = "None"
last_confidence = "0.0%"

def load_ai_mode():
    """
    Step 1: Ask user for mode (Digits vs Alphabets)
    """
    global model, mode_label, class_mapping

    print("\n" + "="*40)
    print("   🎨  AI DOODLE RECOGNIZER  🎨")
    print("="*40)
    print("Select your mode:")
    print("  [1] Digits (0-9)")
    print("  [2] Alphabets (A-Z)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()

    if choice == '1':
        filename = MODEL_DIGITS
        mode_label = "Digits Mode (0-9)"
        class_mapping = {i: str(i) for i in range(10)}
    elif choice == '2':
        filename = MODEL_LETTERS
        mode_label = "Alphabet Mode (A-Z)"
        # Map 0-25 to A-Z
        class_mapping = {i: letter for i, letter in enumerate(string.ascii_uppercase)}
    else:
        print("❌ Invalid choice. Defaulting to Digits.")
        filename = MODEL_DIGITS
        mode_label = "Digits Mode (0-9)"
        class_mapping = {i: str(i) for i in range(10)}

    if not os.path.exists(filename):
        print(f"\n❌ Error: Model file '{filename}' not found!")
        print(f"   Please run the training script for {mode_label} first.")
        exit()

    print(f"\n🚀 Loading {mode_label}...")
    try:
        model = load_model(filename)
        print("✅ Model loaded. Starting interface...")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        exit()

# --- Original Drawing Logic ---
def draw_doodle(event, x, y, flags, param):
    global drawing, last_x, last_y, canvas

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        last_x, last_y = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            cv2.line(canvas, (last_x, last_y), (x, y), 255, 30) 
            last_x, last_y = x, y 

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        last_x, last_y = -1, -1

    elif event == cv2.EVENT_RBUTTONDOWN:
        predict_digit()

def predict_digit():
    global canvas, model, last_prediction, last_confidence
    
    # Process image (Copy -> Threshold -> Contour -> Crop -> Pad -> Resize)
    processed_image = canvas.copy()
    _, thresh = cv2.threshold(processed_image, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        
        cropped_digit = processed_image[y:y+h, x:x+w]
        cropped_digit = cropped_digit.squeeze() # Fix dimension error
        
        # Square Padding
        side = max(w, h)
        square_size = int(side * 1.2)
        if square_size < 28: square_size = 28 
        square_image = np.zeros((square_size, square_size), dtype=np.uint8)
        
        x_offset = (square_size - w) // 2
        y_offset = (square_size - h) // 2
        square_image[y_offset:y_offset+h, x_offset:x_offset+w] = cropped_digit
        
        # Resize & Normalize
        image_28x28 = cv2.resize(square_image, (28, 28), interpolation=cv2.INTER_AREA)
        img_normalized = image_28x28.astype('float32') / 255.0
        img_input = np.expand_dims(img_normalized, axis=0) 

        # Prediction
        prediction = model.predict(img_input, verbose=0)
        class_idx = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        # Map Index to Character (Using the selected mode)
        result_char = class_mapping.get(class_idx, "?")

        # Update Display Variables
        last_prediction = str(result_char)
        last_confidence = f"{confidence:.2f}%"

        print("\n-------------------------------------------")
        print(f"✅ Prediction: ** {result_char} **")
        print(f"   Confidence: {confidence:.2f}%")
        print("-------------------------------------------")

    else:
        print("Please draw something before predicting.")

def main():
    global last_prediction, last_confidence
    
    # 1. Ask for mode FIRST
    load_ai_mode()

    # 2. Setup Window
    cv2.namedWindow('Doodle Predictor')
    cv2.setMouseCallback('Doodle Predictor', draw_doodle)

    print("\n--- Doodle Predictor Running ---")
    print(f"Mode: {mode_label}")
    print("* Left-click drag: Draw")
    print("* Right-click: Predict")
    print("* 'c': Clear | 'q': Quit")

    while True:
        # Create the Bottom Info Panel (Matches original style)
        result_canvas_dummy = np.zeros((100, CANVAS_SIZE, 3), dtype=np.uint8)
        
        # Draw Instructions
        cv2.putText(result_canvas_dummy, "Right-click: Predict | 'c': Clear", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 255), 2)
        
        # Draw Result (Updated dynamically)
        cv2.putText(result_canvas_dummy, f"Prediction: {last_prediction}", (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(result_canvas_dummy, f"Conf: {last_confidence}", (250, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Stack Canvas + Info Panel
        display_img = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        final_display = np.vstack((display_img, result_canvas_dummy))
        
        cv2.imshow('Doodle Predictor', final_display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27: # Quit
            break
        
        if key == ord('c'): # Clear
            canvas[:] = 0 
            last_prediction = "None"
            last_confidence = "0.0%"
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()