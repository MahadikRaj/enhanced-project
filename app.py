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

# --- Setup Canvas (Matches original logic) ---
canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 1), dtype=np.uint8) 
drawing = False 
last_x, last_y = -1, -1 

# --- Drawing Function (Matches original logic) ---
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

# --- Prediction Function (Strictly follows original main.py) ---
def predict_digit():
    global canvas, model
    
    # Use a copy for processing
    processed_image = canvas.copy()

    # 1. Thresholding
    _, thresh = cv2.threshold(processed_image, 10, 255, cv2.THRESH_BINARY)
    
    # 2. Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        
        cropped_digit = processed_image[y:y+h, x:x+w]
        
        # --- CRITICAL FIX FROM ORIGINAL CODE ---
        # Removes the extra dimension (H, W, 1) -> (H, W)
        cropped_digit = cropped_digit.squeeze() 
        
        # 3. Padding (Create square image)
        side = max(w, h)
        square_size = int(side * 1.2)
        if square_size < 28: square_size = 28 
        square_image = np.zeros((square_size, square_size), dtype=np.uint8)
        
        # Center the digit
        x_offset = (square_size - w) // 2
        y_offset = (square_size - h) // 2
        
        square_image[y_offset:y_offset+h, x_offset:x_offset+w] = cropped_digit
        
        # 4. Resize and Normalize
        image_28x28 = cv2.resize(square_image, (28, 28), interpolation=cv2.INTER_AREA)
        img_normalized = image_28x28.astype('float32') / 255.0
        img_input = np.expand_dims(img_normalized, axis=0) # (1, 28, 28)

        # 5. Prediction
        prediction = model.predict(img_input, verbose=0)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        print("\n-------------------------------------------")
        print(f"✅ Prediction Result: The digit is **{predicted_class}**")
        print(f"   Confidence: **{confidence:.2f}%**")
        print("-------------------------------------------")

        # Reset canvas after prediction
        canvas[:] = 0 

    else:
        print("Please draw a digit before predicting.")

# --- Main Application Loop ---
def main():
    cv2.namedWindow('Doodle Predictor')
    cv2.setMouseCallback('Doodle Predictor', draw_doodle)

    print("\n--- Doodle Predictor Running ---")
    print("Instructions:")
    print("* Left-click & drag to draw.")
    print("* Right-click to predict.")
    print("* Press 'c' to clear.")
    print("* Press 'q' to quit.")

    while True:
        # Create display with instructions
        result_canvas_dummy = np.zeros((100, CANVAS_SIZE, 3), dtype=np.uint8)
        cv2.putText(result_canvas_dummy, "Right-click to Predict | 'c' to Clear", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 255), 2, cv2.LINE_AA)
        
        display_img = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        final_display = np.vstack((display_img, result_canvas_dummy))
        
        cv2.imshow('Doodle Predictor', final_display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break
        
        if key == ord('c'):
            canvas[:] = 0 
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()