import cv2
import matplotlib.pyplot as plt

def extract_and_match(img_path1, img_path2):

    img1 = cv2.imread(img_path1, 0)
    img2 = cv2.imread(img_path2, 0)

    orb = cv2.ORB_create(nfeatures=1000)

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    matched_img = cv2.drawMatches(img1, kp1, img2, kp2, matches[:50], None)

    plt.figure(figsize=(12,6))
    plt.imshow(matched_img)
    plt.title("Feature Matching")
    plt.axis('off')
    plt.show()

    return img1, img2