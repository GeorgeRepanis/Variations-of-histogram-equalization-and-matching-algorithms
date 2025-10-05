# hist_utils.py

import numpy as np
from typing import Dict

def calculate_hist_of_img(
    img_array: np.ndarray,
    return_normalized: bool
) -> Dict:
    """
    Υπολογίζει το ιστόγραμμα μιας grayscale εικόνας.

    Args:
        img_array (np.ndarray): Είσοδος εικόνας [0,1] dtype=float
        return_normalized (bool): Επιστρέφει κανονικοποιημένο ή όχι ιστόγραμμα

    Returns:
        Dict: Ιστόγραμμα {στάθμη: count ή συχνότητα}
    """

    # Χειροκίνητη καταμέτρηση τιμών (χωρίς χρήση np.histogram ή np.unique με counts)
    unique_vals = []
    counts = []

    img_list = img_array.flatten().tolist()
    
    for val in img_list:
        if val in unique_vals:
            idx = unique_vals.index(val)
            counts[idx] += 1
        else:
            unique_vals.append(val)
            counts.append(1)

    hist = {}
    total_samples = img_array.size

    for i, val in enumerate(unique_vals):
        if return_normalized:
            hist[val] = counts[i] / total_samples
        else:
            hist[val] = counts[i]

    return hist

def apply_hist_modification_transform(
    img_array: np.ndarray,
    modification_transform: Dict
) -> np.ndarray:
    """
    Εφαρμόζει έναν δοθέντα μετασχηματισμό στάθμης τιμών σε μια εικόνα.

    Args:
        img_array (np.ndarray): Είσοδος εικόνας [0,1] dtype=float
        modification_transform (Dict): Λεξικό {στάθμη εισόδου: στάθμη εξόδου}

    Returns:
        np.ndarray: Εικόνα μετά τον μετασχηματισμό
    """

    # Δημιουργία αντιγράφου για να μην αλλοιωθεί η αρχική εικόνα
    modified_img = np.copy(img_array)

    # Αντικατάσταση κάθε τιμής σύμφωνα με το μετασχηματισμό
    for old_val, new_val in modification_transform.items():
        modified_img[img_array == old_val] = new_val

    return modified_img

