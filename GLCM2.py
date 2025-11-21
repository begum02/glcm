# -*- coding: utf-8 -*-
"""
Created on Mon Dec 19 00:50:10 2022

@author: as
"""

import numpy as np
from skimage import io, color, img_as_ubyte
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics.cluster import entropy

rgbImg = io.imread('apple.png')
grayImg = img_as_ubyte(color.rgb2gray(rgbImg))
# grayImg = color.rgb2gray(rgbImg)
distances = [1, 2, 3]
angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
properties = ['energy', 'homogeneity','correlation']

glcm = graycomatrix(grayImg, 
                    distances=distances, 
                    angles=angles,
                    symmetric=True,
                    normed=True)

feats = np.hstack([graycoprops(glcm, prop).ravel() for prop in properties])