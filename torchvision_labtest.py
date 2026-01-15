import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import requests
import io
import numpy as np
import pandas as pd

# -------------------- Step 1: Streamlit Setup --------------------
st.set_page_config(page_title="Webcam Image Classification", page_icon="📷")
st.title("👁👄👁 Real-Time Webcam Image Classification")
st.caption("Using ResNet-18 pretrained on ImageNet")

# -------------------- Step 2: Load ImageNet Class Labels --------------------
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
response = requests.get(LABELS_URL)
imagenet_classes = [line.strip() for line in response.text.split("\n")]

# -------------------- Step 3: Load Pretrained ResNet-18 --------------------
model = models.resnet18(pretrained=True)
model.eval()  # Set to evaluation mode

# -------------------- Step 4: Define Preprocessing Pipeline --------------------
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -------------------- Step 5: Capture Image --------------------
st.subheader("Capture Image from Webcam")
img_file_buffer = st.camera_input("Take a picture 📸")

if img_file_buffer is not None:
    # Read image
    image = Image.open(img_file_buffer).convert("RGB")
    st.image(image, caption="Captured Image", use_column_width=True)

    # Preprocess image
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)  # Create batch dimension

    # -------------------- Step 6: Run Model Prediction --------------------
    with torch.no_grad():
        output = model(input_batch)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)

    # Get top 5 predictions
    top5_prob, top5_catid = torch.topk(probabilities, 5)
    top5_labels = [imagenet_classes[i] for i in top5_catid.tolist()]
    top5_prob_values = top5_prob.tolist()

    # Display results in table
    df = pd.DataFrame({
        "Class Label": top5_labels,
        "Probability": [f"{p*100:.2f}%" for p in top5_prob_values]
    })

    st.subheader("Top 5 Predictions")
    st.table(df)
