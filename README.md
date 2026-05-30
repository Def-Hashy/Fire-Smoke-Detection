# Fire and Smoke Detection using YOLOv8

## Overview

This project uses YOLOv8 to detect fire and smoke in images, videos, and surveillance streams. The model was trained on a custom dataset obtained from Roboflow and is designed for industrial and public safety monitoring.

## Features

* Real-time fire detection
* Real-time smoke detection
* YOLOv8-based object detection
* Custom dataset training
* Inference on images and videos

## Project Structure

```text
FirenSmoke/
├── dataset.py
├── inference.py
├── script.py
├── requirements.txt
├── README.md
├── results/
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Training

```bash
python script.py
```

## Inference

```bash
python inference.py
```

## Results

The repository includes:

* Precision-Recall Curve
* Confusion Matrix
* Training Metrics
* Sample Detection Outputs

## Technologies Used

* Python
* YOLOv8
* PyTorch
* OpenCV
* Roboflow

## Applications

* Industrial Safety
* Smart Surveillance
* Fire Hazard Monitoring
* Public Infrastructure Safety
