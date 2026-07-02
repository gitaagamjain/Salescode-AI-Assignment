import tkinter as tk
from tkinter import filedialog, messagebox
from predict import predict

def open_file_dialog():
    # Opens the file browser window
    file_path = filedialog.askopenfilename(
        title="Select an Image to Test",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    
    if file_path:
        # Run our prediction (Returns a float from 0.0 to 1.0)
        score = predict(file_path)
        
        # Format the result based on the 0 = Real, 1 = Fake scale
        if score > 0.5:
            result_text = (
                f"🚨 FAKE! (Photo of a Screen)\n\n"
                f"Score: {score}\n"
                f"(1.0 = Fake, 0.0 = Real)"
            )
        else:
            result_text = (
                f"✅ REAL PHOTO\n\n"
                f"Score: {score}\n"
                f"(1.0 = Fake, 0.0 = Real)"
            )
            
        # Pop up a window with the result
        messagebox.showinfo("Prediction Result", result_text)

# Build the tiny app window
root = tk.Tk()
root.title("SalesCode AI - Spot the Fake")
root.geometry("300x150")

# Add some text
label = tk.Label(root, text="Select an image to test for fraud:", pady=15)
label.pack()

# Add the Browse button
btn = tk.Button(root, text="Browse Files", command=open_file_dialog, padx=20, pady=10)
btn.pack()

# Run the app
root.mainloop()