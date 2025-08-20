# import cv2
# from keras.models import load_model
# from PIL import Image
# import numpy as np

# model = load_model(r"C:/Users/rakes/OneDrive/Desktop/brain tumor/BrainTumor15Epochs.keras")

# for i in range(60):
#     image = cv2.imread("C:/Users/rakes/OneDrive/Desktop/brain tumor/pred/pred"+str(i)+".jpg")
#     img = Image.fromarray(image, "RGB")
#     img = img.resize((64, 64))
#     img = np.array(img)
#     input_img = np.expand_dims(img, axis=0)
#     result = model.predict(input_img)
#     if (result == 0):
#         print("Image "+str(i)+" : No Brain Tumor Detected")
#     else:
#         print("Image "+str(i)+" : Brain Tumor Detected")


import cv2
from keras.models import load_model
from PIL import Image
import numpy as np
import os

# Correctly specify the model file path
model_path =  r"C:\Users\rakes\OneDrive\Desktop\BrainTumorBinaryClassification\BrainTumor15Epochs.keras"

# Load the model
if os.path.isfile(model_path):
    model = load_model(model_path)
    print("Model loaded successfully.")
else:
    raise FileNotFoundError(f"Model file not found at: {model_path}")

# Define the directory containing prediction images
prediction_dir = r"C:\Users\rakes\OneDrive\Desktop\BrainTumorBinaryClassification\pred"

# Ensure the prediction directory exists
if not os.path.isdir(prediction_dir):
    raise FileNotFoundError(f"Prediction directory not found: {prediction_dir}")

# Loop through images in the directory
for i in range(60):
    image_path = os.path.join(prediction_dir, f"pred{i}.jpg")
    
    if os.path.isfile(image_path):
        # Read and preprocess the image
        image = cv2.imread(image_path)
        if image is not None:
            img = Image.fromarray(image, "RGB")
            img = img.resize((64, 64))  # Resize to the expected input size
            img = np.array(img)
            input_img = np.expand_dims(img, axis=0)  # Add batch dimension

            # Make a prediction
            result = model.predict(input_img, verbose=0)  # Suppress verbose output
            if result < 0.5:  # Adjust threshold as needed
                print(f"Image {i}: No Brain Tumor Detected")
            else:
                print(f"Image {i}: Brain Tumor Detected")
        else:
            print(f"Image {i}: Could not be read.")
    else:
        print(f"Image {i}: File not found at path {image_path}.")

