import cv2
import os
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils import normalize
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Activation, Dropout, Flatten, Dense
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt


base_directory = r"C:\Users\rakes\OneDrive\Desktop\BrainTumorBinaryClassification"

# Load images and labels
no_tumor_images = os.listdir(base_directory + "\\no\\")
yes_tumor_images = os.listdir(base_directory + "\\yes\\")

dataset = []
label = []

# Read each and every image in no_tumor_image
for i, image_name in enumerate(no_tumor_images):
    if image_name.endswith(".jpg"):  # Better to use `endswith` for extension checking
        image = cv2.imread(base_directory + "\\no\\" + image_name)
        image = Image.fromarray(image, "RGB")
        image = image.resize((64, 64))
        dataset.append(np.array(image))
        label.append(0)

# Read each and every image in yes_tumor_image
for i, image_name in enumerate(yes_tumor_images):
    if image_name.endswith(".jpg"):
        image = cv2.imread(base_directory + "\\yes\\" + image_name)
        image = Image.fromarray(image, "RGB")
        image = image.resize((64, 64))
        dataset.append(np.array(image))
        label.append(1)


# Convert dataset and label to numpy arrays
dataset = np.array(dataset)
label = np.array(label)

# Split dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(dataset, label, test_size=0.2, random_state=0)

# Normalize pixel values
x_train = normalize(x_train, axis=1)
x_test = normalize(x_test, axis=1)

# Define the model architecture
model = Sequential()

model.add(Conv2D(32, (3, 3), input_shape=(64, 64, 3)))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(32, (3, 3), kernel_initializer="he_uniform"))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(32, (3, 3), kernel_initializer="he_uniform"))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(64))
model.add(Activation("relu"))
model.add(Dropout(0.5))
model.add(Dense(1))
model.add(Activation("sigmoid"))

# Compile the model
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

# Train the model and store training history
history = model.fit(x_train, y_train, batch_size=16, verbose=1, epochs=15, validation_data=(x_test, y_test), shuffle=False)

# Plot training and validation accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy Over Epochs')
plt.legend()
plt.show()

# Evaluate model on test data
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# Predict on test data
y_pred_proba = model.predict(x_test)  # Predict probabilities
y_pred = (y_pred_proba > 0.5).astype(int)  # Convert probabilities to binary predictions using a threshold of 0.5

# Calculate confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["No Tumor", "Tumor"], yticklabels=["No Tumor", "Tumor"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Print evaluation metrics
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

# Save the model
model.save("BrainTumor15Epochs.keras")
