# CNN Image Classification using CIFAR-10

## 1. Introduction
This project builds a Convolutional Neural Network (CNN) using TensorFlow
to classify images from the public CIFAR-10 dataset. CIFAR-10 contains
60,000 colour images in 10 classes.

## 2. Objectives
- Load and prepare a public image dataset.
- Build a CNN with at least three convolutional layers.
- Use data augmentation to improve generalization.
- Train the network and monitor validation loss.
- Use early stopping to reduce overfitting.
- Evaluate the model using accuracy, precision, recall, F1-score,
  and a confusion matrix.

## 3. Tools and Technologies
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- CIFAR-10 dataset

## 4. CNN Architecture
The model contains three convolutional blocks:
1. Conv2D (32 filters) + Batch Normalization + ReLU + Max Pooling
2. Conv2D (64 filters) + Batch Normalization + ReLU + Max Pooling
3. Conv2D (128 filters) + Batch Normalization + ReLU + Max Pooling

The output section uses Flatten, Dense, Dropout, and a 10-neuron Softmax
layer to predict one of the ten CIFAR-10 classes.

## 5. Data Augmentation
Random horizontal flipping, rotation, and zooming are applied during
training. Validation and test images are not augmented.

## 6. Training and Early Stopping
The script is configured for up to 15 epochs. Early stopping monitors
validation loss and stops training when it does not improve for three
consecutive epochs. The best weights are restored.

## 7. Evaluation
The program calculates test loss and test accuracy. It also creates a
classification report with precision, recall, and F1-score, and saves
a confusion matrix.

## 8. How to Run
Open a terminal in the project folder and run:

```bash
python -m pip install -r requirements.txt
python cnn_image_classification.py
```

The CIFAR-10 dataset is downloaded automatically the first time it is used.
An internet connection is required for the initial download.

## 9. Output Files
After the program finishes, check the `outputs` folder:
- `best_cnn_model.keras`
- `final_cnn_model.keras`
- `training_history.png`
- `confusion_matrix.png`
- `classification_report.txt`
- `sample_predictions.png`

## 10. Conclusion
This project demonstrates how a CNN can learn image features and classify
images into different categories. Data augmentation and dropout help the
model generalize, while early stopping helps reduce overfitting. The
classification report and confusion matrix provide a clearer view of
the model's performance for each class.

**Important:** Actual accuracy and classification metrics are produced
when the code is run. They are not fixed in advance because results depend
on the training environment and model execution.
