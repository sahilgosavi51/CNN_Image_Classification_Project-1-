"""
Project: CNN Image Classification using CIFAR-10
Author: Student
Description:
This project trains a Convolutional Neural Network (CNN) to classify
images into 10 categories using the CIFAR-10 dataset.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ---------------------------------------------------------
# 1. Basic settings
# ---------------------------------------------------------
SEED = 42
EPOCHS = 15
BATCH_SIZE = 64
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ---------------------------------------------------------
# 2. Load the CIFAR-10 dataset
# ---------------------------------------------------------
print("Loading CIFAR-10 dataset...")
(x_train_full, y_train_full), (x_test, y_test) = (
    tf.keras.datasets.cifar10.load_data()
)

# CIFAR-10 images are 32 x 32 pixels with 3 colour channels.
# Keep a validation set separate from the training set.
x_train = x_train_full[:-5000]
y_train = y_train_full[:-5000].flatten()
x_val = x_train_full[-5000:]
y_val = y_train_full[-5000:].flatten()
y_test = y_test.flatten()

# Convert pixel values from 0-255 to 0-1.
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)
print("Testing images:", x_test.shape)

# ---------------------------------------------------------
# 3. Data augmentation
# ---------------------------------------------------------
# Augmentation is applied only to training images.
data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
    ],
    name="data_augmentation",
)

# ---------------------------------------------------------
# 4. Build the CNN model
# ---------------------------------------------------------
model = tf.keras.Sequential(
    [
        tf.keras.layers.Input(shape=(32, 32, 3)),
        data_augmentation,

        # First convolution block
        tf.keras.layers.Conv2D(32, (3, 3), padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Second convolution block
        tf.keras.layers.Conv2D(64, (3, 3), padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Third convolution block
        tf.keras.layers.Conv2D(128, (3, 3), padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Classification layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.40),
        tf.keras.layers.Dense(10, activation="softmax"),
    ],
    name="cifar10_cnn",
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\nCNN model summary:")
model.summary()

# ---------------------------------------------------------
# 5. Early stopping and model checkpoint
# ---------------------------------------------------------
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1,
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=os.path.join(OUTPUT_DIR, "best_cnn_model.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1,
)

# ---------------------------------------------------------
# 6. Train the model
# ---------------------------------------------------------
print("\nStarting model training...")
history = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping, checkpoint],
    verbose=1,
)

# Save the final model as well.
model.save(os.path.join(OUTPUT_DIR, "final_cnn_model.keras"))

# ---------------------------------------------------------
# 7. Plot training and validation accuracy/loss
# ---------------------------------------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_history.png"), dpi=150)
plt.close()

# ---------------------------------------------------------
# 8. Evaluate the model on test images
# ---------------------------------------------------------
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

print("\nTest Results")
print("Test Loss:", round(float(test_loss), 4))
print("Test Accuracy:", round(float(test_accuracy) * 100, 2), "%")

# ---------------------------------------------------------
# 9. Classification report and confusion matrix
# ---------------------------------------------------------
probabilities = model.predict(x_test, batch_size=BATCH_SIZE, verbose=1)
predictions = np.argmax(probabilities, axis=1)

report = classification_report(
    y_test,
    predictions,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
)

print("\nClassification Report")
print(report)

with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as file:
    file.write("CNN Image Classification - CIFAR-10\n\n")
    file.write(report)
    file.write(f"\nTest loss: {test_loss:.4f}\n")
    file.write(f"Test accuracy: {test_accuracy:.4f}\n")

matrix = confusion_matrix(y_test, predictions)
display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=CLASS_NAMES,
)
fig, ax = plt.subplots(figsize=(10, 10))
display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title("Confusion Matrix - CIFAR-10")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# ---------------------------------------------------------
# 10. Show a few sample predictions
# ---------------------------------------------------------
plt.figure(figsize=(10, 6))
for index in range(10):
    plt.subplot(2, 5, index + 1)
    plt.imshow(x_test[index])
    predicted_name = CLASS_NAMES[predictions[index]]
    actual_name = CLASS_NAMES[y_test[index]]
    plt.title(f"Pred: {predicted_name}\nActual: {actual_name}", fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sample_predictions.png"), dpi=150)
plt.close()

print("\nProject completed successfully.")
print("Check the outputs folder for the report, plots, and saved model.")
