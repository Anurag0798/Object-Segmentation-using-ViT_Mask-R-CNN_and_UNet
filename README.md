# Object Segmentation using ViT, Mask R-CNN, and UNet

This project provides a collection of state-of-the-art deep learning architectures for object segmentation in images, showcasing implementations and real-time demos for three powerful models: Vision Transformer (ViT), Mask R-CNN, and UNet (DeepLabV3). The repository allows users to run live segmentation/classification using their webcam, enabling experimentation and comparison of modern segmentation techniques on-the-fly.

## Features

- **Multiple Segmentation Architectures:**  
  - **Vision Transformer (ViT):** Classifies webcam images in real time using a pre-trained ViT model.
  - **Mask R-CNN:** Performs real-time instance segmentation, drawing masks and bounding boxes for each detected object with class labels.
  - **UNet (DeepLabV3):** Demonstrates semantic segmentation where each class is assigned a unique color, displayed live via webcam.
- **Real-Time Demos:**
  Interactive webcam-based segmentation/classification; press `q` to quit any demo.
- **Modular Structure:**
  Each architecture is implemented in its own script for easy navigation and extension.
- **Colormap Visualizations:**
  Color mask overlays for better interpretability and demo quality.
- **No External Annotation Needed:**
  All models are pre-trained on large datasets (ImageNet, COCO), so you can get started immediately.

## Repository Structure

```
.
├── 01_VIT.py              # Vision Transformer classification demo via webcam [40]
├── 02_Mask_RCNN.py        # Mask R-CNN instance segmentation demo [41]
├── 03_UNet.py             # DeepLabV3/UNet semantic segmentation demo [42]
└── README.md              # Project documentation (this file)
```

## Requirements

- Python 3.7+
- torch
- torchvision
- opencv-python
- numpy
- transformers (for ViT)

**Install all dependencies:**
```bash
pip install torch torchvision opencv-python numpy transformers
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/Anurag0798/Object-Segmentation-using-VIT_MaskRCNN_and_UNet.git

   cd Object-Segmentation-using-VIT_MaskRCNN_and_UNet
   ```

2. **Install dependencies**
   ```bash
   pip install torch torchvision opencv-python numpy transformers
   ```

3. **Run any demo script**
   - **ViT Classifier (Image Classification):**
     ```bash
     python 01_VIT.py
     ```
   - **Mask R-CNN (Instance Segmentation):**
     ```bash
     python 02_Mask_RCNN.py
     ```
   - **UNet (DeepLabV3 Semantic Segmentation):**
     ```bash
     python 03_UNet.py
     ```

   *A webcam window will open. Press `q` to quit.*

## How Each Model Works

### 01_VIT.py (Vision Transformer)
- Loads a pre-trained ViT model from Hugging Face.
- Captures webcam frames, resizes, and classifies the scene.
- Draws the top predicted class label on each frame in real time.

### 02_Mask_RCNN.py
- Initializes PyTorch's Mask R-CNN (ResNet50 backbone, pre-trained on COCO).
- Detects and segments objects on live video, overlays instance masks, and displays class names and scores.
- Each instance is color-coded for clarity.

### 03_UNet.py (DeepLabV3)
- Utilizes torchvision’s DeepLabV3 model for semantic segmentation.
- Assigns each class label a unique color mask and overlays it transparently on the webcam feed.
- Visualization function ensures beautiful colormap assignments per class.

## Customization

- **Try Your Own Images or Videos:**
  Swap webcam input for `cv2.VideoCapture('path/to/video.mp4')` to process a file instead.
- **Change Models or Classes:**
  Load different pre-trained models or alter the class-to-color mapping for custom tasks.
- **Use Different Datasets:**
  Fine-tune or evaluate models on your own segmentation datasets by adapting the scripts.

## License

This project is for research and educational purposes.  
Please check and add a LICENSE file if you wish to specify terms of use or redistribution.

## Acknowledgements

- Hugging Face, PyTorch, and torchvision for pre-trained models and APIs.
- OpenCV for real-time image/video processing support.

## Contributions

Pull requests or suggestions for new architectures, improvements, or bug fixes are welcome!  
If this repo helps your research, demos, or learning, please give it a ⭐ star!