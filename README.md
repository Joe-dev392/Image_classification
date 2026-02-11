# Ga'anda Vowel Character Recognition

A deep learning project that recognizes and translates vowel characters from the Ga'anda language (a vowel-based writing system native to northern Nigeria) using Convolutional Neural Networks (CNN).

## Project Overview

The Ga'anda language, spoken in Adamawa State, Nigeria, has a unique vowel-based character system. This project implements an image classification model that:
- Scans images of Ga'anda vowel characters
- Recognizes the character using a trained CNN model
- Displays the translation and character identification

The model is trained to classify five vowels: **a, e, i, o, u**

## Features

- **CNN-based Classification**: Uses a Convolutional Neural Network with multiple layers for robust feature extraction
- **Data Augmentation**: Implements random rotation and zoom for improved generalization
- **Dropout Regularization**: Prevents overfitting with 0.2 dropout rate
- **Image Preprocessing**: Automatic rescaling and normalization of input images
- **Training Visualization**: Displays accuracy and loss curves for both training and validation sets

## Dataset Structure

The project expects the following directory structure:

```
dataset/
├── train/
│   ├── a/
│   ├── e/
│   ├── i/
│   ├── o/
│   └── u/
└── test/
    ├── a/
    ├── e/
    ├── i/
    ├── o/
    └── u/
```

**Image Requirements:**
- Size: 320×320 pixels
- Format: JPG, PNG
- Color: RGB (3-channel)

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager

### Required Libraries

```bash
pip install tensorflow keras numpy matplotlib pillow
```

Or install from the requirements file:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare Your Dataset

Organize your Ga'anda vowel character images into the `dataset/` directory following the structure above. Each vowel should have its own subdirectory with labeled training and test images.

### 2. Run the Notebook

Open `Character Recognition.ipynb` in Jupyter Notebook or VS Code:

```bash
jupyter notebook "Character Recognition.ipynb"
```

### 3. Training the Model

Execute the notebook cells sequentially:

1. **Import Libraries** - Load TensorFlow, Keras, and visualization tools
2. **Load Dataset** - Images are loaded from `dataset/train` and `dataset/test`
3. **Data Augmentation** - Applies random transformations for training robustness
4. **Build Model** - Creates CNN architecture with Conv2D, MaxPooling, and Dense layers
5. **Train Model** - Runs 15 epochs with Adam optimizer
6. **Evaluate Performance** - Displays accuracy and loss graphs

### 4. Test Recognition

Test the model with individual images:

```python
from keras.preprocessing import image
import numpy as np

# Load and preprocess image
test_img = image.load_img('test_a.jpg')
test_img_resized = test_img.resize((320, 320))
test_array = image.img_to_array(test_img_resized)
test_array = np.expand_dims(test_array, axis=0)

# Get prediction
result = model.predict(test_array)
predicted_vowel = result.argmax()

# Maps: 0=a, 1=e, 2=i, 3=o, 4=u
vowels = ['a', 'e', 'i', 'o', 'u']
print(f"Predicted: {vowels[predicted_vowel]}")
```

## Model Architecture

```
Input (320, 320, 3)
    ↓
Data Augmentation (Random Rotation, Zoom)
    ↓
Rescaling (1/255 normalization)
    ↓
Conv2D (16 filters, 3×3 kernel) + ReLU
    ↓
MaxPooling2D
    ↓
Conv2D (32 filters, 3×3 kernel) + ReLU
    ↓
MaxPooling2D
    ↓
Conv2D (64 filters, 3×3 kernel) + ReLU
    ↓
MaxPooling2D
    ↓
Dropout (0.2)
    ↓
Flatten
    ↓
Dense (128 units) + ReLU
    ↓
Dense (5 units) → Output [a, e, i, o, u]
```

**Model Configuration:**
- **Optimizer**: Adam
- **Loss Function**: Sparse Categorical Crossentropy
- **Metrics**: Accuracy
- **Epochs**: 15
- **Batch Size**: 32
- **Image Input Size**: 320×320 pixels

## Project Structure

```
Image_classification/
├── Character Recognition.ipynb    # Main training and evaluation notebook
├── README.md                       # This file
├── dataset/                        # Training and test dataset
├── assets/                         # Saved model files
└── test_*.jpg                      # Sample test images
```

## Training Results

The model is trained for 15 epochs with:
- **Training Set**: 80% of images from `dataset/train`
- **Validation Set**: 20% of images from `dataset/test`
- **Loss Function**: Sparse Categorical Crossentropy with logits
- **Enhancement**: Data augmentation (rotation 0.1, zoom 0.1)

The notebook generates training history plots showing:
- Training vs Validation Accuracy
- Training vs Validation Loss

## Output & Translation

After prediction, the model outputs:
1. **Prediction Array**: Raw logits for each vowel class
2. **Class Index**: The predicted vowel (0-4)
3. **Visual Display**: Shows the input image with the identified Ga'anda vowel

**Class Mapping:**
- 0 → a
- 1 → e
- 2 → i
- 3 → o
- 4 → u

## Saved Model

The trained model is saved in TensorFlow SavedModel format:

```python
tf.saved_model.save(model, "assets")
```

This allows you to load and reuse the trained model:

```python
loaded_model = tf.keras.models.load_model('assets')
```

## Performance Considerations

- **Overfitting Prevention**: Dropout layer (0.2) reduces overfitting
- **Data Augmentation**: Random rotations and zoom improve generalization
- **Image Normalization**: Rescaling ensures consistent feature values
- **Cache & Prefetch**: Optimizes dataset loading for faster training

## Troubleshooting

**Issue**: Dataset not found
- **Solution**: Ensure `dataset/train` and `dataset/test` directories exist with vowel subdirectories

**Issue**: Out of memory errors
- **Solution**: Reduce batch size in `flow_from_directory()` or `image_dataset_from_directory()`

**Issue**: Low accuracy
- **Solution**: Ensure quality training data, try increasing epochs or adjusting augmentation parameters

## Future Enhancements

- Support for consonant characters in addition to vowels
- Real-time camera input for character recognition
- Confidence score visualization
- Batch processing for multiple images
- Web interface for character translation
- Export recognition results to text files

## References

- TensorFlow Documentation: https://www.tensorflow.org/
- Keras Guide: https://keras.io/
- Ga'anda Language: Research from University of Nigeria and linguistic databases

## License

This project is created for educational and research purposes in computational linguistics and character recognition.

## Contact

For questions about this project or the Ga'anda language character recognition, please refer to the project documentation or contact the maintainers.
