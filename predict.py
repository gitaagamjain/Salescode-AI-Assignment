import sys
import cv2
import numpy as np
import joblib
import time
import os

# Load the trained model once when the script starts
try:
    model = joblib.load('model.pkl')
except FileNotFoundError:
    print("Error: model.pkl not found. Please run train.py first.")
    sys.exit(1)

def predict(image_path):
    start_time = time.time()
    
    # 1. Load image in color to extract HSV features
    img_color = cv2.imread(image_path)
    if img_color is None:
        return 0.5 
        
    # Convert to grayscale for our structural features
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    
    # Feature 1: Structural Sharpness (Laplacian)
    lap_var = cv2.Laplacian(img_gray, cv2.CV_64F).var()
    
    # Feature 2: Moiré Pattern/Frequency (FFT)
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    mag_spectrum = 20 * np.log(np.abs(fshift) + 1)
    fft_mean = np.mean(mag_spectrum)
    
    # Feature 3 & 4: Color Emissivity (HSV Saturation & Brightness spread)
    hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
    sat_std = np.std(hsv[:, :, 1])
    val_std = np.std(hsv[:, :, 2])
    
    # Bundle the features exactly how the Random Forest expects them
    features = [[lap_var, fft_mean, sat_std, val_std]]
    
    # 2. Predict the probability 
    probabilities = model.predict_proba(features)[0]
    screen_probability = probabilities[1]
    
    end_time = time.time()
    latency_ms = (end_time - start_time) * 1000
    
    # Uncomment the next line if you want to see latency in your terminal
    # print(f"[Latency: {latency_ms:.2f} ms]") 
    
    return round(screen_probability, 2)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        image_to_test = sys.argv[1]
        score = predict(image_to_test)
        print(f"-> {score}")
    else:
        print("Please provide an image path.")