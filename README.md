# Neural Network Image Classification – Fashion MNIST

**Willis College – BIA 230, Assignment 12: Neural Network and Deep Learning Basics**
**Author:** Tuzinde Mundende

## Project overview

This project builds, trains and evaluates a simple feedforward neural network that classifies clothing images into 10 categories. It uses TensorFlow/Keras in Google Colab.

The notebook covers:

1. **Data loading and visualization.** Loads Fashion MNIST with Keras and shows 5 sample images per class.
2. **Preprocessing.** Scales pixels to the 0–1 range, one-hot encodes the labels, and holds out 10% of the training set for validation.
3. **Model.** The network is Flatten → Dense(256, ReLU) → Dense(128, ReLU) → Dense(10, Softmax), with 235,146 parameters.
4. **Training.** Uses the Adam optimizer, categorical crossentropy loss, batch size 64 and 15 epochs, and monitors the validation set.
5. **Evaluation.** Reports test accuracy, precision, recall, F1-score, a classification report and a confusion matrix.
6. **Experiments.** Compares different numbers of layers, layer sizes and optimizers (Adam, SGD, RMSprop), and tests data augmentation with `ImageDataGenerator` (rotation, shifts, zoom and horizontal flip).

## Dataset

[Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist) has 70,000 grayscale images, each 28×28 pixels: 60,000 for training and 10,000 for testing. There are 10 balanced classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot.

## Results

**Main model (2 hidden layers, Adam, 15 epochs):** test accuracy **87.7%**, macro F1 0.877

| Class | F1 | Class | F1 |
|---|---|---|---|
| Trouser | 0.976 | Dress | 0.876 |
| Bag | 0.972 | T-shirt/top | 0.823 |
| Sandal | 0.966 | Pullover | 0.797 |
| Ankle boot | 0.942 | Coat | 0.786 |
| Sneaker | 0.935 | Shirt | 0.692 |

**Experiments (10 epochs each):**

| Model | Parameters | Test Accuracy |
|---|---|---|
| 1 layer (128) | 101,770 | 0.872 |
| 2 layers (256-128) Adam | 235,146 | **0.876** |
| 3 layers (512-256-128) | 567,434 | 0.871 |
| 2 layers SGD | 235,146 | 0.841 |
| 2 layers RMSprop | 235,146 | 0.854 |
| 2 layers + augmentation | 235,146 | 0.812 |

**Key findings:**
- Adam was the best optimizer.
- Adding a third layer did not help.
- The main confusions were between Shirt, T-shirt, Pullover and Coat.
- Validation accuracy levelled off after about 8 epochs while training accuracy kept rising, which is a sign of overfitting.
- Data augmentation lowered accuracy for this simple network. A dense network cannot handle shifted or rotated images well, and it would need more epochs.

## How to run the notebook

1. Open `Assignment12_Neural_Network_Fashion_MNIST.ipynb` in [Google Colab](https://colab.research.google.com/). Use **File → Open notebook → GitHub** and paste this repository's URL.
2. Click **Runtime → Run all**. Fashion MNIST downloads automatically through Keras, so you don't need to upload anything.
3. The full run takes about 11 minutes on a CPU runtime. A GPU runtime is faster: use **Runtime → Change runtime type**.
4. All charts are shown in the notebook and saved as PNG files.

## Requirements

Python 3 with `tensorflow`, `numpy`, `pandas`, `matplotlib`, `seaborn` and `scikit-learn`. All of these come pre-installed in Google Colab.
