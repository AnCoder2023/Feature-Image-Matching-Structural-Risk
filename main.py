from src.feature_matching import extract_and_match
from src.optical_flow import compute_optical_flow
from src.strain_stress import compute_strain_stress
from src.risk_model import train_risk_model

img1, img2 = extract_and_match("data/image1.jpg", "data/image2.jpg")

flow, magnitude = compute_optical_flow(img1, img2)

strain, stress = compute_strain_stress(magnitude)

train_risk_model(stress)