# Image-classifier-for-clothing-photos

## Objective
Predict which of 10 clothing categories a 28×28 grayscale image belongs to.

## Dataset
[Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) by Zalando Research: 60,000 training and 10,000 test images, with balanced classes. The notebook downloads it automatically from the authors' GitHub repository.

## Approach
1. Explore the data: class counts, sample images, average image per class, PCA projection.
2. Hold out 10,000 training images for validation.
3. Compare a majority-class baseline, logistic regression, random forest, neural networks and an RBF SVM, using raw pixels or pixels plus HOG features.
4. Evaluate the best validation model on the test set.

## Results
| Model | Validation accuracy |
|---|---|
| RBF SVM (PCA on pixels + HOG) | 91.5% |
| Neural network (pixels + HOG) | 90.6% |
| Neural network (pixels) | 89.8% |
| Random forest | 88.4% |
| Logistic regression | 86.3% |
| Majority-class baseline | 10.0% |

The SVM reached **90.4% test accuracy**. Shirt was the hardest class (71.8% recall).

## How to run
Requirements: Python 3, `numpy pandas matplotlib scikit-learn scikit-image`.

    pip install numpy pandas matplotlib scikit-learn scikit-image jupyter
    jupyter notebook fashion_mnist_classification.ipynb

Then run all cells. It also works in Google Colab. No GPU is needed; an internet connection is needed to download the data.

## Limitations
Each model was tried with one configuration on one random split. A convolutional neural network would be a natural next step.
