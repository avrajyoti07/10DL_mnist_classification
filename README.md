# MNIST Digit Classification — Deeper Neural Network (Keras)

🔗 **Repo:** [github.com/avrajyoti07/10DL_mnist_classification](https://github.com/avrajyoti07/10DL_mnist_classification)

A deeper feedforward neural network for classifying handwritten digits from **MNIST**, built with `keras`. This is the tenth project in my Deep Learning starter phase — a follow-up to the earlier [Hand Digits Classification](https://github.com/avrajyoti07/2DL_Hand_Digits_Classification) project, this time with an extra hidden layer, explicit pixel normalization, and a proper multi-class `softmax` output.

## What's in this repo

| File | Description |
|---|---|
| `4mnist_classification.ipynb` | Main notebook — data loading, preprocessing, model building, training, and single-image prediction |
| `README.md` | You're here |

## Dataset

**MNIST** handwritten digits, loaded directly via `keras.datasets.mnist` (no manual download needed):

- 60,000 training images, 10,000 test images
- Each image is 28×28 pixels, grayscale, labeled 0–9

## What the notebook does

1. **Load** MNIST via `keras.datasets.mnist.load_data()`
2. **Explore & visualize** — check shapes and preview a sample digit with `plt.imshow`
3. **Normalize** pixel values from `0–255` to `0–1` for both train and test sets
4. **Build a 3-layer network**:
   - `Flatten(input_shape=(28,28))` — flattens each image into a 784-length vector directly inside the model
   - `Dense(128, activation='relu')`
   - `Dense(32, activation='relu')`
   - `Dense(10, activation='softmax')` — one output probability per digit class
5. **Inspect the architecture** with `model.summary()` → **104,938** total trainable parameters
6. **Compile** with `sparse_categorical_crossentropy` loss, `Adam` optimizer, and accuracy metric
7. **Train** for 25 epochs with a 20% validation split
8. **Predict and evaluate** — get class probabilities with `model.predict`, convert to labels with `argmax(axis=1)`, and score with `sklearn`'s `accuracy_score`
9. **Plot** training vs. validation loss and accuracy curves across the 25 epochs
10. **Predict a single digit** — visualize one test image and run the model on it individually (reshaped to include a batch dimension) to see a single, real prediction

## Concepts covered

- Using a `Flatten` layer as part of the model itself, instead of manually reshaping data before training
- Normalizing image pixel values before training
- A deeper feedforward network (two hidden layers: 128 → 32 neurons) with `relu`, ending in `Dense(10, softmax)` for multi-class classification
- `sparse_categorical_crossentropy` — cross-entropy loss for multi-class problems where labels are plain integers rather than one-hot vectors
- Correctly converting `softmax` probabilities into predicted labels with `argmax(axis=1)` across 10 output neurons
- Making a single-sample prediction by reshaping one image to include a batch dimension (`(1, 28, 28)`)

## Tech stack

- Python 3
- `tensorflow` / `keras`
- `matplotlib`
- `scikit-learn` (for `accuracy_score`)

## Getting started

**1. Clone the repo**
```bash
git clone https://github.com/avrajyoti07/10DL_mnist_classification.git
cd 10DL_mnist_classification
```

**2. Install dependencies**
```bash
pip install tensorflow matplotlib scikit-learn
```

**3. Run the notebook**
```bash
jupyter notebook 4mnist_classification.ipynb
```
Run all cells top to bottom. MNIST downloads automatically on first run (needs an internet connection).

## Results

| Metric | Value |
|---|---|
| Architecture | `784 → 128 (relu) → 32 (relu) → 10 (softmax)` |
| Total parameters | 104,938 |
| Epochs | 25 |
| Test accuracy | **97.46%** |

## Key takeaway

Going one hidden layer deeper than the earlier [Hand Digits Classification](https://github.com/avrajyoti07/2DL_Hand_Digits_Classification) project (128 → 32 vs. a single 100-neuron layer) lands at a similar ~97–98% test accuracy. That's a useful signal in itself: a plain feedforward network on MNIST plateaus around here, and pushing meaningfully past it usually calls for a different architecture — like a CNN — rather than just stacking more dense layers.

## Next steps

- [ ] Try a CNN (`Conv2D` + `MaxPooling2D`) and compare accuracy against this feedforward version
- [ ] Add a confusion matrix to see which digits get confused with each other
- [ ] Try data augmentation (small rotations/shifts) to improve robustness
- [ ] Save the trained model (`model.save(...)`) so it can be reloaded without retraining

## Related projects in this series

- [1. Perceptron Demo](https://github.com/avrajyoti07/1DL_Perceptron_demo)
- [2. Hand Digits Classification](https://github.com/avrajyoti07/2DL_Hand_Digits_Classification)
- [3. Activation Functions](https://github.com/avrajyoti07/3DL_Activation_Function)
- [4. Matrix Basics](https://github.com/avrajyoti07/4DL_Matrix_Basics)
- [5. Loss & Cost Functions](https://github.com/avrajyoti07/5DL_Loss_-_Cost_Function)
- [6. Gradient Descent](https://github.com/avrajyoti07/6DL_Gradient_Discent)
- [7. Perceptron Trick](https://github.com/avrajyoti07/7DL_Perceptron_Trick)
- [8. Hinge Loss Perceptron](https://github.com/avrajyoti07/8DL_Hinge_Loss_Perceptron)
- [9. Customer Churn Prediction (ANN)](https://github.com/avrajyoti07/9DL_Customer_Churn_Prediction)

## Author

Built by [avrajyoti07](https://github.com/avrajyoti07) as part of a Deep Learning learning journey.
Feel free to fork, star, or open an issue if you spot something to improve!

## License

This project is open source under the [MIT License](LICENSE).
