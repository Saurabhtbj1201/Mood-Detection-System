<div align="center">

# 🎭 Mood Detection System

### Real-time Facial Emotion Recognition using Deep Learning

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![GitHub Stars](https://img.shields.io/github/stars/Saurabhtbj1201/Mood-Detection-System?style=for-the-badge)](https://github.com/Saurabhtbj1201/Mood-Detection-System/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/Saurabhtbj1201/Mood-Detection-System?style=for-the-badge)](https://github.com/Saurabhtbj1201/Mood-Detection-System/network)
[![GitHub Issues](https://img.shields.io/github/issues/Saurabhtbj1201/Mood-Detection-System?style=for-the-badge)](https://github.com/Saurabhtbj1201/Mood-Detection-System/issues)

</div>

---

## 📋 Table of Contents

- [🎯 Overview](#-overview)
- [✨ Features](#-features)
- [🏗️ Architecture](#️-architecture)
- [🛠️ Technologies Used](#️-technologies-used)
- [📊 Dataset](#-dataset)
- [🧠 Model Architecture](#-model-architecture)
- [⚙️ Installation](#️-installation)
- [🚀 Usage](#-usage)
- [📁 Project Structure](#-project-structure)
- [📈 Results](#-results)
- [🔮 Future Improvements](#-future-improvements)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [👨‍💻 Author](#-author)

---

## 🎯 Overview

**Mood Detection System** is an advanced deep learning project that detects and classifies human emotions in real-time using facial expressions. The system leverages Convolutional Neural Networks (CNN) to analyze facial features and predict seven different emotional states with high accuracy.

This project combines computer vision and deep learning to create an intelligent system capable of understanding human emotions, making it useful for applications in:
- 🏥 Mental health monitoring
- 📚 Educational technology
- 🎮 Gaming and entertainment
- 🤖 Human-computer interaction
- 📱 Social media applications
- 🎬 Video conferencing tools

---

## ✨ Features

<div align="center">

| Feature | Description |
|---------|-------------|
| 🎥 **Real-time Detection** | Processes webcam feed in real-time for instant emotion recognition |
| 🎭 **7 Emotion Classes** | Detects Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise |
| 🧠 **Deep CNN Model** | Uses a 4-layer convolutional neural network for high accuracy |
| 📸 **Image Processing** | Supports both static images and live video streams |
| 🎯 **Face Detection** | Automated face detection using Haar Cascade Classifier |
| 📊 **Data Augmentation** | Enhanced training with rotation, zoom, and flip transformations |
| 💪 **Robust Training** | Trained on thousands of facial expression images |
| ⚡ **Fast Inference** | Optimized for quick predictions with minimal latency |

</div>

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     MOOD DETECTION PIPELINE                      │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Input Source       │
                    │  (Webcam/Image)      │
                    └──────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  Face Detection      │
                    │  (Haar Cascade)      │
                    └──────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  Preprocessing       │
                    │  (Grayscale, Resize) │
                    └──────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   CNN Model          │
                    │   (Emotion Predict)  │
                    └──────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Output Display     │
                    │   (Emotion Label)    │
                    └──────────────────────┘
```

---

## 🛠️ Technologies Used

<div align="center">

### Programming Language
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

### Deep Learning Frameworks
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)

### Computer Vision
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

### Data Processing
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

</div>

### Core Libraries

- **TensorFlow/Keras**: Building and training the CNN model
- **OpenCV**: Real-time computer vision and face detection
- **NumPy**: Numerical computations and array operations
- **ImageDataGenerator**: Data augmentation for robust training

---

## 📊 Dataset

The model is trained on a comprehensive facial expression dataset containing:

- **7 Emotion Categories**: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
- **Training Data**: Thousands of 48x48 grayscale face images
- **Validation Data**: Separate test set for model evaluation
- **Data Augmentation**: Applied rotation (30°), shear (0.3), zoom (0.3), and horizontal flip

### Dataset Structure
```
data/
├── train/
│   ├── angry/
│   ├── disgusted/
│   ├── fearful/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprised/
└── test/
    ├── angry/
    ├── disgusted/
    ├── fearful/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprised/
```

---

## 🧠 Model Architecture

The CNN model consists of multiple layers designed for optimal feature extraction:

### Network Structure

```python
Model: Sequential
_________________________________________________________________
Layer (type)                 Output Shape              Params
=================================================================
Conv2D (32 filters)          (None, 46, 46, 32)        320
Conv2D (64 filters)          (None, 44, 44, 64)        18,496
MaxPooling2D                 (None, 22, 22, 64)        0
Dropout (0.1)                (None, 22, 22, 64)        0
Conv2D (128 filters)         (None, 20, 20, 128)       73,856
MaxPooling2D                 (None, 10, 10, 128)       0
Dropout (0.1)                (None, 10, 10, 128)       0
Conv2D (256 filters)         (None, 8, 8, 256)         295,168
MaxPooling2D                 (None, 4, 4, 256)         0
Dropout (0.1)                (None, 4, 4, 256)         0
Flatten                      (None, 4096)              0
Dense (512 units)            (None, 512)               2,097,664
Dropout (0.2)                (None, 512)               0
Dense (7 units, softmax)     (None, 7)                 3,591
=================================================================
Total params: 2,489,095
Trainable params: 2,489,095
```

### Key Features
- ✅ **4 Convolutional Blocks** with increasing filter sizes (32→64→128→256)
- ✅ **MaxPooling Layers** for spatial dimension reduction
- ✅ **Dropout Regularization** to prevent overfitting
- ✅ **Dense Layers** with 512 neurons for classification
- ✅ **Softmax Activation** for multi-class probability distribution
- ✅ **Adam Optimizer** with categorical crossentropy loss

---

## ⚙️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Webcam (for real-time detection)

### Step-by-Step Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/Saurabhtbj1201/Mood-Detection-System.git
   cd Mood-Detection-System
   ```

2. **Create Virtual Environment** (Recommended)
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download Pre-trained Model**
   - Ensure `model_file_30epochs.h5` is in the project directory
   - If training from scratch, prepare the dataset in the `data/` folder

---

## 🚀 Usage

### 1️⃣ Real-time Emotion Detection (Webcam)

```bash
python testdata.py
```

**Instructions:**
- The webcam will open automatically
- Your face will be detected with a bounding box
- The detected emotion will be displayed above the box
- Press **'q'** to quit

### 2️⃣ Train Your Own Model

```bash
python main.py
```

**Training Parameters:**
- Epochs: 30
- Batch Size: 32
- Input Shape: 48x48 grayscale images
- Output: `model_file.h5`

### 3️⃣ Test on Static Images

Modify `testdata.py` to load a specific image:

```python
frame = cv2.imread("your_image.jpg")
```

---

## 📁 Project Structure

```
mood-detection/
│
├── data/                          # Dataset directory
│   ├── train/                     # Training images
│   │   ├── angry/
│   │   ├── disgusted/
│   │   ├── fearful/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprised/
│   └── test/                      # Testing images
│       └── [same structure]
│
├── main.py                        # Model training script
├── testdata.py                    # Real-time detection script
├── test.py                        # Testing utilities
│
├── model_file.h5                  # Trained model (after training)
├── model_file_30epochs.h5         # Pre-trained model (30 epochs)
│
├── haarcascade_frontalface_default.xml  # Face detection model
│
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── LICENSE                        # License information
└── .gitignore                     # Git ignore rules
```

---

## 📈 Results

### Model Performance

| Metric | Value |
|--------|-------|
| **Training Accuracy** | ~85-90% |
| **Validation Accuracy** | ~80-85% |
| **Epochs** | 30 |
| **Batch Size** | 32 |
| **Optimizer** | Adam |

### Emotion Detection Examples

The model successfully detects emotions across different:
- 👤 Face orientations
- 💡 Lighting conditions
- 🎭 Expression intensities
- 🌈 Skin tones

---

## 🔮 Future Improvements

- [ ] 🎯 Improve model accuracy with deeper architectures (ResNet, VGG)
- [ ] 📱 Deploy as a mobile application (Android/iOS)
- [ ] 🌐 Create a web interface using Flask/Django
- [ ] 📊 Add emotion intensity detection (mild, moderate, intense)
- [ ] 🔄 Implement multi-face detection and tracking
- [ ] 💾 Add emotion history tracking and analytics
- [ ] 🎨 Create visualization dashboard for emotion trends
- [ ] 🔊 Add audio-based emotion detection (speech analysis)
- [ ] 🧪 Experiment with transfer learning (pre-trained models)
- [ ] 🚀 Optimize for edge devices (Raspberry Pi, NVIDIA Jetson)

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Fork the Repository**
2. **Create a Feature Branch**
   ```bash
   git checkout -b feature/AmazingFeature
   ```
3. **Commit Your Changes**
   ```bash
   git commit -m 'Add some AmazingFeature'
   ```
4. **Push to the Branch**
   ```bash
   git push origin feature/AmazingFeature
   ```
5. **Open a Pull Request**

### Contribution Guidelines
- Follow PEP 8 style guide for Python code
- Add comments and documentation for new features
- Test your changes thoroughly before submitting
- Update README if you add new features

---

## How Can You Contribute?

### 🐛 Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When you create a bug report, include as many details as possible:

- **Use a clear and descriptive title**
- **Describe the exact steps to reproduce the problem**
- **Provide specific examples**
- **Describe the behavior you observed and what you expected**
- **Include screenshots if possible**
- **Include your environment details** (OS, Python version, library versions)

### 💡 Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, include:

- **Use a clear and descriptive title**
- **Provide a detailed description of the suggested enhancement**
- **Explain why this enhancement would be useful**
- **List some examples of where this would be beneficial**

### 🔧 Pull Requests

1. Fork the repo and create your branch from `main`
2. If you've added code that should be tested, add tests
3. Ensure your code follows the existing style
4. Write clear commit messages
5. Update documentation as needed

### 📝 Code Style Guidelines

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) style guide
- Use meaningful variable names
- Add comments for complex logic
- Keep functions small and focused
- Write docstrings for functions and classes

### 🧪 Testing

- Test your changes thoroughly before submitting
- Ensure the model works with different images
- Test on different operating systems if possible
- Verify webcam functionality

### 📚 Documentation

- Update README.md if you change functionality
- Add comments to explain complex code
- Update requirements.txt if you add dependencies
- Document any new features or changes

## Development Process

1. **Fork** the repository
2. **Clone** your fork: `git clone https://github.com/saurabhtbj1201/mood.git`
3. **Create a branch**: `git checkout -b feature/amazing-feature`
4. **Make your changes**
5. **Commit**: `git commit -m 'Add amazing feature'`
6. **Push**: `git push origin feature/amazing-feature`
7. **Open a Pull Request**

## Project Structure

```
mood-detection/
├── main.py              # Training script
├── testdata.py          # Testing script
├── data/                # Dataset
├── requirements.txt     # Dependencies
└── README.md           # Documentation
```

## Questions?

Feel free to contact me or open an issue for any questions!

**Thank you for contributing! 🚀**

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025 Saurabh Kumar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction.
```

---

## 👨‍💻 Author

<div align="center">

### © Made with ❤️ by Saurabh Kumar. All Rights Reserved 2025

<!-- Profile Section with Photo and Follow Button -->
<a href="https://github.com/Saurabhtbj1201">
  <img src="https://github.com/Saurabhtbj1201.png" width="100" style="border-radius: 50%; border: 3px solid #0366d6;" alt="Saurabh Profile"/>
</a>

### [Saurabh Kumar](https://github.com/Saurabhtbj1201)

<a href="https://github.com/Saurabhtbj1201">
  <img src="https://img.shields.io/github/followers/Saurabhtbj1201?label=Follow&style=social" alt="GitHub Follow"/>
</a>

### 🔗 Connect With Me

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/saurabhtbj1201)
[![Twitter](https://img.shields.io/badge/Twitter-1DA1F2?style=for-the-badge&logo=twitter&logoColor=white)](https://twitter.com/saurabhtbj1201)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://instagram.com/saurabhtbj1201)
[![Facebook](https://img.shields.io/badge/Facebook-1877F2?style=for-the-badge&logo=facebook&logoColor=white)](https://facebook.com/saurabh.tbj)
[![Portfolio](https://img.shields.io/badge/Portfolio-FF5722?style=for-the-badge&logo=todoist&logoColor=white)](https://gu-saurabh.site)
[![WhatsApp](https://img.shields.io/badge/WhatsApp-25D366?style=for-the-badge&logo=whatsapp&logoColor=white)](https://wa.me/9798024301)

---

<p align="center">
  <strong>Made with ❤️ by Saurabh Kumar</strong>
  <br>
  ⭐ Star this repo if you find it helpful!
</p>

![Repo Views](https://komarev.com/ghpvc/?username=Saurabhtbj1201&style=flat-square&color=red)

</div>

---

<div align="center">

### 💝 If you like this project, please give it a ⭐ and share it with others!

**Happy Coding! 🚀**

</div>
