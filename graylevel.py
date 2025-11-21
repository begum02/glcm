# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 00:35:01 2025

@author: sezer
"""

import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

def extract_glcm_features(image, distances=None):
    """
    Extracts texture features using Gray Level Co-occurrence Matrix (GLCM)
    from a grayscale image. Returns a dictionary of feature values.
    """
    if distances is None:
        distances = [1, 2, 3]  # <-- değiştir: istediğiniz mesafe listesi
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Compute GLCM for 4 angles and distance = 1
    glcm = graycomatrix(
        gray, 
        distances=distances,
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        symmetric=True, 
        normed=True
    )

    # Compute 6 common texture features
    features = {}
    feature_names = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    for name in feature_names:
        values = graycoprops(glcm, name)
        features[name] = np.mean(values)  # average over 4 directions
    return features



def process_dataset(dataset_path, distances=None):
    """
    Reads all images from subfolders inside dataset_path,
    extracts GLCM features, and returns a DataFrame.
    Each subfolder name is treated as a class label.
    """
    if distances is None:
        distances = [1, 2, 3]
    data = []
    labels = []

    for class_name in os.listdir(dataset_path):
        class_folder = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_folder):
            continue

        print(f" Processing class: {class_name}")

        for file in os.listdir(class_folder):
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff")):
                file_path = os.path.join(class_folder, file)
                img = cv2.imread(file_path)
                if img is None:
                    continue
                # Optional resize for consistency
                img = cv2.resize(img, (128, 128))

                features = extract_glcm_features(img, distances=distances)
                features["class"] = class_name
                data.append(features)

    df = pd.DataFrame(data)
    return df


def save_to_arff(df, filename="glcm_features.arff"):
    """
    Saves a DataFrame to an ARFF file (for WEKA).
    """
    with open(filename, "w") as f:
        f.write("@RELATION glcm_features\n\n")
        for col in df.columns[:-1]:
            f.write(f"@ATTRIBUTE {col} NUMERIC\n")
        classes = ",".join(sorted(df["class"].unique()))
        f.write(f"@ATTRIBUTE class {{{classes}}}\n\n")
        f.write("@DATA\n")
        for _, row in df.iterrows():
            f.write(",".join(map(str, row.values)) + "\n")
    print(f"ARFF file saved: {filename}")



if __name__ == "__main__":
    import sys
    base = os.path.dirname(__file__)
    default_dataset = os.path.join(base, "garbage_classification")

    # Varsayılan: proje içindeki 'garbage_classification' klasörü
    dataset_path = default_dataset

    # İsterseniz komut satırından yolu geçebilirsiniz: python graylevel.py "C:\yol\to\dataset"
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        dataset_path = sys.argv[1]

    print(f"[INFO] Using dataset_path = {dataset_path}")
    distances = [1, 2, 3]   # <-- burayı istediğiniz distances ile değiştirin
    df = process_dataset(dataset_path, distances=distances)
    print("\nExtracted Features:\n", df.head())
    save_to_arff(df, "glcm_features3.arff")
