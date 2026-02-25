import cv2
import numpy as np
import matplotlib.pyplot as plt

def compute_optical_flow(img1, img2):

    flow = cv2.calcOpticalFlowFarneback(
        img1, img2,
        None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )

    magnitude, angle = cv2.cartToPolar(flow[...,0], flow[...,1])

    plt.imshow(magnitude, cmap='hot')
    plt.title("Optical Flow Magnitude")
    plt.colorbar()
    plt.show()

    return flow, magnitude