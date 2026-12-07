# Handwritten Digit Recognizer (MNIST CNN)

A Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify handwritten digits (0–9) from the MNIST dataset with ~99% test accuracy.

## Architecture

- **Conv2D (32 filters, 3×3, ReLU)** → **MaxPooling2D (2×2)**
- **Conv2D (64 filters, 3×3, ReLU)** → **MaxPooling2D (2×2)**
- **Flatten** → **Dense (128, ReLU)** → **Dropout (0.5)** → **Dense (10, Softmax)**

## Results

![Training Metrics](assets/training_metrics.png)

##Demo
![running the demo](assets/DIGIT_RECOGNIZER.png)

## How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/404Arish/mnist-digit-recognizer.git](https://github.com/404Arish/mnist-digit-recognizer.git)
   cd mnist-digit-recognizer
   ```
2. Launch the interactive drawing app in a virtual environment:
   ```bash
   .\venv\Scripts\python.exe app.py
   ```
