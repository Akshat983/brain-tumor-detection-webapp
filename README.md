# Brain Tumor Detection from MRI — Web Application (IIIT Bhopal)

An AI-powered medical imaging web application for classifying brain MRI scans into **4 diagnostic classes** (**Glioma**, **Meningioma**, **No Tumor**, **Pituitary**) using deep learning models with **Grad-CAM** visual localization and **Explainable AI (X-AI)** clinical insights.

## Features

- **4-Class Brain MRI Classification:** Predicts `Glioma`, `Meningioma`, `No Tumor`, and `Pituitary`.
- **Multi-Model Architecture & Ensemble Consensus:**
  - **ResNet-50** (97.78% test accuracy)
  - **Custom CNN** (97.13% test accuracy)
  - **EfficientNet-B0** (95.83% test accuracy)
  - **Accuracy-Weighted Ensemble** combining all three models
- **Grad-CAM Visual Attention:** Generates heatmaps highlighting the MRI regions driving the model's prediction.
- **Explainable AI (X-AI) Clinical Profile:** Provides severity grade, anatomical location, tumor subtype, and clinical protocol recommendations.
- **1-Click Benchmark Samples:** Includes 4 sample MRI scans (`glioma_sample.jpg`, `meningioma_sample.jpg`, `no_tumor_sample.jpg`, `pituitary_sample.jpg`) for instant verification.

## Tech Stack

- **Backend:** Python, Flask
- **Deep Learning:** TensorFlow / Keras (`.h5` model weights)
- **Image Processing & X-AI:** OpenCV, Pillow, NumPy, Grad-CAM (`tf.GradientTape`)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (Fetch API, Drag & Drop)

## Project Structure

```text
webapp/
├── app.py                  # Flask server, preprocessing, model inference & Grad-CAM
├── models/                 # Place trained .h5 model files here (ignored by Git)
│   ├── cnn_model.h5
│   ├── resnet50_model.h5
│   └── efficientnetb0_model.h5
├── static/
│   ├── css/style.css
│   ├── js/app.js
│   └── samples/            # Benchmark MRI sample images
├── templates/
│   └── index.html          # Main web interface
└── elements/               # Institute logo & team photos
```

## Setup & Run Locally

1. **Install dependencies:**
   ```bash
   pip install flask tensorflow opencv-python pillow numpy matplotlib
   ```

2. **Add trained model weights:**
   Place the trained `.h5` files (`cnn_model.h5`, `resnet50_model.h5`, `efficientnetb0_model.h5`) inside `models/`.
   *(Note: `.h5` files are excluded from Git via `.gitignore` because `resnet50_model.h5` is ~221 MB, exceeding GitHub's 100 MB file limit.)*

3. **Run the Flask server:**
   ```bash
   python app.py
   ```

4. Open **http://localhost:5000** in your browser.

## Team — IIIT Bhopal

- **Faculty Co-ordinator:** Dr. Yatendra Sahu (Dept. of CSE, IIIT Bhopal)
- **Researchers:** Akshat, Abhinav (B.Tech CSE, IIIT Bhopal)
