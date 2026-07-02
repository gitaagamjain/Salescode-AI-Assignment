import os
import cv2
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def extract_features(image_path):
    # Load in color this time to catch screen light emissions
    img_color = cv2.imread(image_path)
    if img_color is None:
        return None
        
    # Convert to grayscale for our structural features
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    
    # 1. Structural Sharpness (Laplacian)
    lap_var = cv2.Laplacian(img_gray, cv2.CV_64F).var()
    
    # 2. Moiré Pattern/Frequency (FFT)
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    mag_spectrum = 20 * np.log(np.abs(fshift) + 1)
    fft_mean = np.mean(mag_spectrum)
    
    # 3. Color Emissivity (HSV Saturation & Brightness spread)
    hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
    sat_std = np.std(hsv[:, :, 1]) # Spread of color saturation
    val_std = np.std(hsv[:, :, 2]) # Spread of brightness
    
    return [lap_var, fft_mean, sat_std, val_std]

def load_data(folder, label):
    X = []
    y = []
    print(f"Extracting enhanced features from {folder}...")
    for filename in os.listdir(folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            path = os.path.join(folder, filename)
            features = extract_features(path)
            if features:
                X.append(features)
                y.append(label)
    return X, y

# Load the data (0 = Real, 1 = Screen)
X_real, y_real = load_data('real', 0)
X_screen, y_screen = load_data('screen', 1)

X = X_real + X_screen
y = y_real + y_screen

print("\nTraining the Random Forest model...")
# An ensemble of 50 tiny trees. Fast, cheap, highly accurate.
clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42) 
clf.fit(X, y)

predictions = clf.predict(X)
acc = accuracy_score(y, predictions) * 100
print(f"Model Training Accuracy: {acc:.2f}%")

joblib.dump(clf, 'model.pkl')
print("Enhanced model saved successfully as 'model.pkl'!")