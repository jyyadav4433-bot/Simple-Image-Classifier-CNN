# Simple Image Classifier (CIFAR-10)

This project trains a basic Convolutional Neural Network (CNN) on the CIFAR-10 dataset using TensorFlow/Keras.

## What this covers
- Dataset loading and train/validation/test split
- Image preprocessing (normalization)
- CNN model building
- Model training with early stopping
- Evaluation with accuracy, macro precision, and macro recall
- Saving model and training history
- Optional single-image prediction

## Project structure
- `main.py` - Training and prediction script
- `requirements.txt` - Python dependencies
- `models/` - Saved trained model (created automatically)
- `artifacts/` - Training history (created automatically)

## Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train the model
```powershell
python main.py --mode train --epochs 30 --batch-size 64 --learning-rate 0.001
```

## Predict a single image
Use an image file from your machine. The image is resized to `32x32` before prediction.

```powershell
python main.py --mode predict --image-path "path\\to\\image.jpg" --model-path "models/cifar10_cnn.keras"
```

## Notes
- First training run downloads CIFAR-10 automatically.
- If you want faster experimentation, reduce epochs (for example, `--epochs 3`).
- You can extend this with data augmentation and deeper CNNs.
