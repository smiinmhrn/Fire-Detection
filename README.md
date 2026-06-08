# Deep Learning Fire Detection Using PyTorch & VGG11

This repository contains a robust, end-to-end Deep Learning pipeline for **Fire Detection** in images. The project leverages **Transfer Learning** using a pretrained VGG11 architecture combined with a custom binary classifier head, optimized for high accuracy and efficiency.

---

## 🚀 Key Features

* **Transfer Learning & Feature Extraction:** Utilizes a pretrained `VGG11` model on ImageNet. Convolutional layers are frozen to retain general visual features while training a custom classifier.
* **Custom Binary Classifier:** Features a tuned fully-connected network with `ReLU` activation and a `Dropout (0.4)` layer to heavily prevent overfitting.
* **Advanced Data Augmentation:** Dynamically enhances dataset diversity via random flips, rotations ($15^\circ$), color jittering, and affine transformations to simulate real-world environmental and lighting variations.
* **Mixed Precision Training:** Uses `torch.amp.autocast` and `GradScaler` to accelerate training speed and minimize GPU memory footprint.
* **Early Stopping & Learning Rate Scheduling:** Employs `StepLR` to dynamically decay the learning rate and an Early Stopping mechanism (`patience=10`) to achieve optimal convergence without overfitting.
* **Complete Evaluation Matrix:** Generates training history curves (Loss & Accuracy) and displays a detailed **Confusion Matrix** on the test dataset.

---

## 🛠️ Tech Stack & Libraries

The project is built entirely using Python and the following key libraries:

* **Core DL Framework:** `PyTorch`, `TorchVision`
* **Dataset Management:** `kagglehub` (for direct downloading), `pathlib` (for object-oriented path handling)
* **Metrics & Evaluation:** `scikit-learn` (Confusion Matrix), `Matplotlib` (Data Visualization)
* **Utility:** `tqdm` (Progress bars for training epochs)

---

## 📊 Pipeline Architecture

### 1. Data Preprocessing & Augmentation
Images are loaded from Kaggle (`phylake1337/fire-dataset`). The dataset is split randomly into **70% Training**, **15% Validation**, and **15% Testing** using a fixed seed (`seed=42`) for full reproducibility.
* **Train Transforms:** Resize (256x256), Random Horizontal Flip, Random Rotation, Color Jitter, Random Affine, Tensor Conversion, and ImageNet Normalization.
* **Val/Test Transforms:** Only Resize (256x256) and Normalization are applied to preserve raw evaluation integrity.

### 2. Model Structure
The base network is `VGG11` (pretrained). The classifier head is completely customized as follows:

| Layer Type | Configuration / Output Shape | Purpose |
| :--- | :--- | :--- |
| **Flatten** | 25088 features | Flattens VGG11 feature maps |
| **Linear** | 25088 $\rightarrow$ 1024 | Rich feature representation |
| **ReLU** | Activation Function | Non-linear mapping |
| **Dropout** | Rate = `0.4` | Mitigates overfitting |
| **Linear** | 1024 $\rightarrow$ 1 | Binary logit output (`Fire` vs `Non-Fire`) |

### 3. Hyperparameters & Training Configurations

* **Batch Size:** `64` (Selected after extensive grid testing between 32 and 128 for best accuracy performance)
* **Loss Function:** `BCEWithLogitsLoss` (Combines Sigmoid + BCE for superior numerical stability)
* **Optimizer:** `AdamW` (Learning Rate = `0.001`, offers better weight decay compliance than standard Adam)
* **LR Scheduler:** `StepLR` (Decreases LR by `gamma=0.1` every `step_size=5` epochs)
* **Max Epochs:** `20` (With early stopping monitoring `val_loss`)

---

## 📈 Challenges & Solutions

* **Challenge 1: Limited Dataset & Overfitting**
  * *Solution:* Implemented rigorous **Data Augmentation** techniques alongside a `0.4` **Dropout** rate in the fully connected layers to enforce generalization.
* **Challenge 2: Long Training Times**
  * *Solution:* Leveraged **Mixed Precision Training** (`FP16`), allowing the network to train significantly faster on compatible GPUs.
* **Challenge 3: Training Stability**
  * *Solution:* Frozen the convolutional feature extractors and applied `BCEWithLogitsLoss` to protect the model from exploding/vanishing gradient anomalies.

