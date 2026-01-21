#  Facial Emotion Recognition using CNN (FER-2013)

##  Project Overview

Facial expressions play a vital role in human communication. Automatic emotion recognition from facial images is an important application in human–computer interaction, psychological analysis, surveillance systems, and interactive AI applications.

This project implements a **Facial Emotion Recognition (FER)** system using **Convolutional Neural Networks (CNNs)** on the **FER-2013 dataset**.  
The goal is to classify grayscale facial images into seven emotion categories:

**Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**

The complete deep learning pipeline is covered — from dataset cleaning and preprocessing to CNN architecture design, training optimization, and performance evaluation.

---

##  Project Objective

The primary objective of this project is:

- To design and train a Convolutional Neural Network capable of automatically learning discriminative facial features.
- To perform **multi-class emotion classification** on facial images.
- To analyze model performance using quantitative metrics and visual evaluation.
- To study the impact of regularization and training strategies on generalization performance.

---

##  Dataset Description

**Dataset Name:** FER-2013 Facial Expression Dataset  
**Source:** Kaggle  
**Link:** https://www.kaggle.com/datasets/msambare/fer2013  
**Image Size:** 48 × 48 pixels  
**Color Mode:** Grayscale  
**Format:** Class-wise directory structure  

### Emotion Classes

- Angry  
- Disgust  
- Fear  
- Happy  
- Neutral  
- Sad  
- Surprise  

Each class directory contains facial images labeled with the corresponding emotion.

---

##  Dataset Cleaning and Sanitization

Before training, the dataset was carefully cleaned to ensure data integrity and avoid runtime errors during training.

### Cleaning Steps Performed

- Scanned all class subdirectories recursively.
- Verified valid image formats using the Pillow (PIL) library.
- Removed corrupted or unreadable image files.
- Removed unsupported file formats.

### Purpose

This step ensured:

- Only valid image files are passed to the data loader.
- No training interruptions due to corrupted files.
- Stable and reproducible training execution.

---

##  Data Exploration

After cleaning, exploratory analysis was performed to understand dataset characteristics.

### Exploration Tasks

- Counted the number of images per emotion class to inspect dataset balance.
- Visualized randomly selected images from each class to verify:
  - Correct labeling
  - Proper grayscale loading
  - Visual diversity of expressions

This step provided insights into class distribution and helped anticipate potential class imbalance issues.

---

##  Data Preprocessing

Data loading and preprocessing were handled using **TensorFlow’s ImageDataGenerator**, enabling efficient on-the-fly data feeding to the CNN.

### Preprocessing Pipeline

- Image resizing to **48 × 48 pixels**.
- Conversion to **grayscale**.
- Pixel normalization by rescaling values from **[0–255] → [0–1]**.
- One-hot encoding of emotion labels.
- **Validation split:** 20% of training data reserved for validation.
- **Batch size:** 64.

### Advantages

- Automatic batch loading from directory structure.
- Reduced memory overhead.
- Consistent preprocessing across training and validation sets.

---

##  CNN Model Architecture

A custom Convolutional Neural Network was built using the **Keras Sequential API**.

### Architectural Design

The network consists of multiple convolutional blocks designed to learn hierarchical facial features:

| Block | Filters | Purpose |
|--------|----------|---------|
| Conv Block 1 | 32 | Extract low-level edges and textures |
| Conv Block 2 | 64 | Capture local facial patterns |
| Conv Block 3 | 128 | Learn mid-level facial structures |
| Conv Block 4 | 256 | Capture complex expression features |
| Conv Block 5 | 512 | Learn high-level discriminative features |

### Each Convolution Block Includes

- Convolution Layer with **ReLU activation**
- **Batch Normalization** for stable learning
- **MaxPooling** for spatial downsampling
- **Dropout** for regularization

### Additional Regularization

- **L2 weight regularization** applied to convolutional layers to penalize large weights and reduce overfitting.

### Classification Head

- Flatten layer to convert feature maps into a 1D vector.
- Fully connected Dense layer with **1024 neurons**.
- Final **Softmax output layer** with 7 neurons (one per emotion class).

---

##  Model Compilation

The CNN model was compiled with suitable optimization settings for multi-class classification.

### Compilation Parameters

- **Optimizer:** Adam  
- **Loss Function:** Categorical Cross-Entropy  
- **Evaluation Metric:** Accuracy  

### Justification

- Adam optimizer provides adaptive learning rates for faster convergence.
- Categorical cross-entropy is appropriate for one-hot encoded multi-class problems.
- Accuracy provides intuitive performance tracking.

---

##  Training Strategy

The model was trained in batches to efficiently utilize GPU resources.

### Training Configuration

- **Batch size:** 64  
- **Epochs:** Up to 10  
- **Steps per epoch:** Computed to ensure full dataset coverage per epoch.

Training and validation data were fed using ImageDataGenerator pipelines.

---

##  Training Callbacks

To optimize training efficiency and prevent overfitting, multiple callbacks were implemented.

### Callbacks Used

- **ModelCheckpoint**
  - Saves the best model based on minimum validation loss.

- **EarlyStopping**
  - Stops training if validation loss does not improve for several epochs.

- **ReduceLROnPlateau**
  - Automatically reduces learning rate when validation performance stagnates.

- **CSVLogger**
  - Stores training logs for later analysis.

### Benefits

- Prevents unnecessary training once convergence is reached.
- Improves model generalization.
- Enables reproducible experiment tracking.

---

##  Model Evaluation

After training, the model was evaluated on both training and test datasets.

### Evaluation Techniques

- `model.evaluate()` to obtain final loss and accuracy.
- **Confusion Matrix** for class-wise error analysis.
- **Classification Report** including:
  - Precision
  - Recall
  - F1-score
 
| Model | Training Accuracy | Validation Accuracy |
|--------|------------------|---------------------|
| Custom CNN | 64.39% | 55.98% |
| CNN + Augmentation | 52.59% | 56.21% |
| VGGNet Transfer Learning | **68.81%** | **63.07%** |

**Observation:**  
Transfer Learning with VGGNet achieved the best generalization performance.

---

##  Visual Performance Analysis

To further inspect model behavior:

- Training vs validation **accuracy and loss curves** were plotted to monitor learning trends and detect overfitting.
- Random test images were displayed with:
  - True emotion label
  - Predicted emotion label

This visual verification helped confirm real-world prediction reliability.

---

## Final Outcome

The trained CNN achieved strong classification performance and demonstrated good generalization across all seven emotion classes.  
The complete pipeline successfully showcases:

- Robust data preprocessing
- Effective CNN architecture design
- Regularization and optimization techniques
- Comprehensive evaluation methodology

---

##  Technologies Used

- Python  
- TensorFlow / Keras  
- NumPy, Pandas  
- Matplotlib, Seaborn  
- Pillow (PIL)  
- OpenCV  
- Google Colab  

---

##  Key Learnings

- CNNs effectively learn hierarchical facial features.
- Dataset cleaning is crucial for stable training.
- Batch normalization and dropout improve convergence and generalization.
- Callbacks significantly enhance training efficiency.
- Proper evaluation metrics provide deep insights into model performance.

---

##  Future Enhancements

- Fine-tune deeper CNN layers for improved accuracy.
- Experiment with Transfer Learning (VGG, ResNet, EfficientNet).
- Apply class balancing techniques.
- Deploy as a real-time webcam-based emotion recognition system.

---


