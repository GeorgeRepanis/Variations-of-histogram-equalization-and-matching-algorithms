# demo.py

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

from hist_modif import perform_hist_eq, perform_hist_matching
from hist_utils import calculate_hist_of_img

# Συνάρτηση για να φορτώσουμε εικόνα ως grayscale [0,1]
def load_grayscale_image(filepath):
    img = Image.open(filepath)
    bw_img = img.convert("L")
    img_array = np.array(bw_img).astype(float) / 255.0
    return img_array

# Συνάρτηση για να φτιάξουμε γρήγορα σύγκριση εικόνων και ιστογραμμάτων
def plot_comparison(img_input, img_output, img_ref, mode, process_type, save_folder, figure_id):
    cols = 3 if img_ref is not None else 2
    fig, axs = plt.subplots(2, cols, figsize=(5*cols, 8))

    # Πρώτη γραμμή: εικόνες
    axs[0, 0].imshow(img_input, cmap='gray', vmin=0, vmax=1)
    axs[0, 0].set_title('Input Image')
    axs[0, 0].axis('off')

    axs[0, 1].imshow(img_output, cmap='gray', vmin=0, vmax=1)
    axs[0, 1].set_title('Output Image')
    axs[0, 1].axis('off')

    if img_ref is not None:
        axs[0, 2].imshow(img_ref, cmap='gray', vmin=0, vmax=1)
        axs[0, 2].set_title('Reference Image')
        axs[0, 2].axis('off')

    # Δεύτερη γραμμή: ιστογράμματα (Πιο γρήγορα με numpy.histogram)
    bins = np.linspace(0, 1, 256)

    axs[1, 0].hist(img_input.flatten(), bins=bins, color='black')
    axs[1, 0].set_title('Input Histogram')
    axs[1, 0].set_xlim(0, 1)

    axs[1, 1].hist(img_output.flatten(), bins=bins, color='black')
    axs[1, 1].set_title('Output Histogram')
    axs[1, 1].set_xlim(0, 1)

    if img_ref is not None:
        axs[1, 2].hist(img_ref.flatten(), bins=bins, color='black')
        axs[1, 2].set_title('Reference Histogram')
        axs[1, 2].set_xlim(0, 1)

    plt.tight_layout()
    filename = f"{save_folder}/{process_type}_{mode}_{figure_id}.jpg"
    plt.savefig(filename, format='jpg', dpi=150)  # Χαμηλώνουμε dpi για ταχύτητα
    plt.close()

# Δημιουργία φακέλου για αποθήκευση εξόδων
save_folder = "outputs"
os.makedirs(save_folder, exist_ok=True)

# Διαβάζουμε τις εικόνες
input_img = load_grayscale_image("input_img.jpg")
ref_img = load_grayscale_image("ref_img.jpg")

# Εξισορρόπηση Ιστογράμματος (Histogram Equalization)
modes = ["greedy", "non-greedy", "post-disturbance"]

for idx, mode in enumerate(modes):
    print(f"Performing Histogram Equalization - Mode: {mode}")
    equalized_img = perform_hist_eq(input_img, mode)
    plot_comparison(input_img, equalized_img, None, mode, "Equalization", save_folder, idx)

# Αντιστοίχιση Ιστογράμματος (Histogram Matching)
for idx, mode in enumerate(modes):
    print(f"Performing Histogram Matching - Mode: {mode}")
    matched_img = perform_hist_matching(input_img, ref_img, mode)
    plot_comparison(input_img, matched_img, ref_img, mode, "Matching", save_folder, idx)

print("✅ Όλα τα plots αποθηκεύτηκαν στον φάκελο 'outputs'!")
