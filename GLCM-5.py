# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 00:25:29 2025

@author: sezer
"""

import os
import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops
import pandas as pd

# Path to your main dataset folder
dataset_path = r"C:\Users\sezer\Desktop\BIRUNI2025+2026\GORUNTU-ISLEME\W5\ST2\PetImages"  # change this to your folder path

# Function to extract GLCM features from an image
def extract_glcm_features(img):
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Compute GLCM
    glcm = graycomatrix(gray, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4],
                        symmetric=True, normed=True)
    # Extract texture features (averaged over 4 directions)
    features = {}
    feature_names = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    for name in feature_names:
        value = graycoprops(glcm, name)
        features[name] = np.mean(value)
    return features

# Read images and extract features
data_list = []
labels = []

for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)
    if not os.path.isdir(class_path):
        continue
    for filename in os.listdir(class_path):
        if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff")):
            file_path = os.path.join(class_path, filename)
            img = cv2.imread(file_path)
            if img is None:
                continue
            features = extract_glcm_features(img)
            features["class"] = class_name
            data_list.append(features)

# Create DataFrame
df = pd.DataFrame(data_list)

# --- Save manually as ARFF file ---
arff_file = "glcm_features2.arff"
with open(arff_file, "w") as f:
    f.write("@RELATION glcm_features\n\n")
    for col in df.columns[:-1]:
        f.write(f"@ATTRIBUTE {col} NUMERIC\n")
    class_values = ",".join(sorted(df["class"].unique()))
    f.write(f"@ATTRIBUTE class {{{class_values}}}\n\n")
    f.write("@DATA\n")
    for _, row in df.iterrows():
        f.write(",".join(map(str, row.values)) + "\n")

print(f" ARFF file successfully created: {arff_file}")


