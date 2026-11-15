# 🩻 Medical Image Segmentation Using U-Net

A deep learning-based medical image segmentation project that uses **U-Net with a pretrained ResNet34 encoder** to segment lung regions from chest X-ray images.

The project leverages transfer learning and pixel-level segmentation to identify lung regions, helping extract meaningful anatomical information from chest radiographs.

## 🚀 Project Overview

Medical image segmentation is an important task in computer vision that involves identifying and isolating specific anatomical structures from medical images.

This project implements a U-Net architecture with a ResNet34 encoder pretrained on ImageNet to perform lung segmentation on chest X-ray images using the Montgomery County Chest X-ray dataset.

## ✨ Key Features

- Lung segmentation from chest X-ray images.
- U-Net architecture with pretrained ResNet34 encoder.
- Transfer learning using ImageNet pretrained weights.
- Image preprocessing and resizing to 256 × 256.
- Binary segmentation using Dice Loss and Binary Cross-Entropy.
- Model evaluation using Dice Score, IoU, Precision, and Recall.
- Visualization of original X-rays, ground-truth masks, and predicted masks.

## 🧠 Model Architecture

**U-Net + ResNet34 Encoder**

- Encoder: Pretrained ResNet34 extracts hierarchical image features.
- Decoder: U-Net decoder progressively reconstructs spatial information.
- Skip Connections: Preserve fine-grained spatial details.
- Output: Pixel-wise binary segmentation mask.

## 📂 Dataset

**Montgomery County Chest X-ray Dataset**

The dataset contains chest X-ray images and corresponding lung segmentation masks.

- 704+ chest X-ray images.
- Corresponding lung segmentation annotations.
- Image-mask pairs used for supervised learning.

Dataset source: [Montgomery County Chest X-ray Dataset](https://openi.nlm.nih.gov/)

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **Model Architecture:** U-Net, ResNet34
- **Libraries:** NumPy, Pandas, OpenCV, Matplotlib
- **Evaluation:** Dice Score, IoU, Precision, Recall
- **Pretrained Weights:** ImageNet

## ⚙️ Project Workflow

1. Dataset collection and image-mask pairing.
2. Image preprocessing and resizing to 256 × 256.
3. Data preparation and train-validation splitting.
4. U-Net model construction with ResNet34 encoder.
5. Model training using Dice + Binary Cross-Entropy loss.
6. Model evaluation using segmentation metrics.
7. Prediction visualization and mask comparison.

## 📊 Evaluation Metrics

The model is evaluated using:

| Metric | Description |
|---|---|
| Dice Score | Measures overlap between predicted and actual masks |
| IoU | Measures intersection over union |
| Precision | Measures correctly predicted foreground pixels |
| Recall | Measures how many actual foreground pixels were detected |

## 📸 Results

Add your segmentation visualizations here.

Recommended comparison:

- Original Chest X-ray
- Ground Truth Mask
- Predicted Segmentation Mask

<!-- Add your result images below -->
<!-- ![Segmentation Results](results/segmentation_results.png) -->

## 📁 Project Structure

```text
medical-image-segmentation/
│
├── dataset/
│   ├── images/
│   └── masks/
│
├── notebooks/
│   └── medical_image_segmentation.ipynb
│
├── models/
│   └── best_model69.keras
│
├── results/
│   └── segmentation_results.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Adjust the directory structure to match your actual repository.*

## 🔧 Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/medical-image-segmentation.git
cd medical-image-segmentation
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the environment**

Windows:
```bash
venv\Scripts\activate
```

Linux / macOS:
```bash
source venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the notebook**

```bash
jupyter notebook
```

Open the notebook inside the `notebooks/` directory and execute the cells.

## 🔮 Future Improvements

- Experiment with attention-based U-Net architectures.
- Apply data augmentation to improve generalization.
- Explore Dice Score and IoU optimization.
- Deploy the trained model through a FastAPI-based inference API.
- Extend segmentation to additional anatomical structures.

## ⚠️ Disclaimer

This project is intended for educational and research purposes only. It is not designed for clinical diagnosis or medical decision-making.

## 👨‍💻 Author

**Swaraj Kumar Sahoo**

Integrated M.Sc. Mathematics | NIT Rourkela

[GitHub](https://github.com/Jaraws12)
