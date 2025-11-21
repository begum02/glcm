# -*- coding: utf-8 -*-
"""
Created on Sun Dec 18 23:17:52 2022

@author: as
"""

import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage import io, color, img_as_ubyte
# GLCM properties
def contrast_feature(matrix_coocurrence):
    contrast = graycoprops(matrix_coocurrence, 'contrast')
    return "Contrast = ", contrast

def dissimilarity_feature(matrix_coocurrence):
    dissimilarity = graycoprops(matrix_coocurrence, 'dissimilarity')    
    return "Dissimilarity = ", dissimilarity

def homogeneity_feature(matrix_coocurrence):
    homogeneity = graycoprops(matrix_coocurrence, 'homogeneity')
    return "Homogeneity = ", homogeneity

def energy_feature(matrix_coocurrence):
    energy = graycoprops(matrix_coocurrence, 'energy')
    return "Energy = ", energy

def correlation_feature(matrix_coocurrence):
    correlation = graycoprops(matrix_coocurrence, 'correlation')
    return "Correlation = ", correlation
img = io.imread('apple.png')

gray = color.rgb2gray(img)
image = img_as_ubyte(gray)
io.imshow(image)

bins = np.array([0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 255]) #16-bit
inds = np.digitize(image, bins)

max_value = inds.max()+1
matrix_coocurrence = graycomatrix(inds, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], 
                                  levels=max_value, normed=False, symmetric=False)
print("Contrast =", contrast_feature(matrix_coocurrence))
print("Dissimilarity =", dissimilarity_feature(matrix_coocurrence))
print("Homogeneity =", homogeneity_feature(matrix_coocurrence))
print("Energy =", energy_feature(matrix_coocurrence))
print("Correlation =", correlation_feature(matrix_coocurrence))

