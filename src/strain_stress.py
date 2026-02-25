import numpy as np
import matplotlib.pyplot as plt

def compute_strain_stress(magnitude, young_modulus=200e9):

    strain_x = np.gradient(magnitude, axis=0)
    strain_y = np.gradient(magnitude, axis=1)

    strain = np.sqrt(strain_x**2 + strain_y**2)

    stress = young_modulus * strain

    plt.imshow(strain, cmap='jet')
    plt.title("Strain Map")
    plt.colorbar()
    plt.show()

    return strain, stress