# 🌿 PlantVillage Crop Disease Detection using MobileNetV3

A deep learning project for classifying crop diseases from leaf images using MobileNetV3_Large, trained on the [PlantVillage dataset]. Deployed with a FastAPI backend for easy integration and usage.


## 🚀 Features

- Crop disease classification across 15+ classes  
- Supports both local image files and HTTP image URLs  
- Fast and lightweight MobileNetV3_Large architecture  
- RESTful API for real-time deployment (via FastAPI)  
- Confidence score output for each prediction  



## 🧪 Inference via CLI

```bash
python inference.py --input "image1.JPG"

- Supports local paths or HTTP image links

🌐 Run FastAPI Server

uvicorn app:app --host 0.0.0.0 --port 8000

## Send Image for Prediction

curl -X POST http://localhost:8000/predict -F "file=@image1.JPG"


### Directory Structure

B4_PLANTVILLAGE/
├── app.py                 # FastAPI backend
├── inference.py           # CLI prediction script
├── trained.py             # (Optional) training logic
├── weights/               # Folder for final_model.pt
    ├──final_model.pt
├── LICENSE.md             #Apache License
├── metadata.json          # Model metadata
├── contributor.md         # Credits and contributions
├── image1.JPG             # Sample input image
├── image2.JPG             # Sample input image
├── README.md              # Documentation
├── requirements.txt       # Dependencies


### Requirements

- Install all required dependencies:  pip install -r requirements.txt



🧠 Model Info

Backbone: MobileNetV3_Large

Input size: 224x224

Classes: 15+ plant diseases

Normalization: ImageNet mean/std



## Training Details

The model was fine-tuned using the official MobileNetV3_Large from torchvision.

- Dataset: PlantVillage from Kaggle (structured as `train/val` folders)
- Architecture: MobileNetV3_Large (pretrained on ImageNet)
- Classifier Modified: `model.classifier[3]` updated to match number of classes
- Image Size: 224 × 224
- Batch Size: 32
- Epochs: 5
- Loss Function: Cross Entropy Loss
- Optimizer: Adam
- Learning Rate: 0.0001
- Data Augmentation: Only normalization (ImageNet mean/std)
- Hardware: CPU or GPU (auto-detected)

### Training Script
Run training using:

python trained.py --data_path path/to/dataset --output_dir weights --epochs 5 --batch_size 32

This will save the trained model to weights/final_model.pt.