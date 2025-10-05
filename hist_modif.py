# hist_modif.py

import numpy as np
from typing import Dict

from hist_utils import calculate_hist_of_img, apply_hist_modification_transform

def perform_hist_modification(
    img_array: np.ndarray,
    hist_ref: Dict,
    mode: str
) -> np.ndarray:
    """
    Τροποποιεί το ιστόγραμμα μιας εικόνας ώστε να προσεγγίσει το δοθέν hist_ref.

    Args:
        img_array (np.ndarray): Grayscale εικόνα εισόδου με τιμές [0,1]
        hist_ref (Dict): Επιθυμητό ιστόγραμμα εξόδου {στάθμη: συχνότητα}
        mode (str): "greedy", "non-greedy", ή "post-disturbance"

    Returns:
        np.ndarray: Εικόνα μετά την τροποποίηση
    """

    # Εύρεση του ιστόγραμματος εισόδου (όχι κανονικοποιημένου)
    hist_input = calculate_hist_of_img(img_array, return_normalized=False)

    # Αν mode είναι "post-disturbance", προσθέτουμε τυχαίο θόρυβο
    if mode == "post-disturbance":
        unique_vals = sorted(list(hist_input.keys()))
        d = unique_vals[1] - unique_vals[0] if len(unique_vals) > 1 else 1.0  # υπολογισμός d

        noise = np.random.uniform(
            low=-d/2,
            high=d/2,
            size=img_array.shape
        )
        img_array = img_array + noise
        img_array = np.clip(img_array, 0, 1)  # διατήρηση εντός [0,1]
        
        hist_input = calculate_hist_of_img(img_array, return_normalized=False)

    # Sort στάθμες εισόδου και εξόδου
    input_levels = sorted(hist_input.keys())
    output_levels = sorted(hist_ref.keys())

    N = img_array.size  # συνολικό πλήθος samples
    target_counts = {lvl: int(hist_ref[lvl] * N) for lvl in output_levels}

    modification_transform = {}

    # Αλγοριθμική προσέγγιση ανά mode
    idx_in = 0  # δείκτης στις στάθμες εισόδου
    idx_out = 0  # δείκτης στις στάθμες εξόδου
    current_count = 0

    while idx_in < len(input_levels) and idx_out < len(output_levels):
        f_val = input_levels[idx_in]
        g_val = output_levels[idx_out]

        count_f = hist_input[f_val]
        target_g = target_counts[g_val]

        if mode == "greedy":
            current_count += count_f
            modification_transform[f_val] = g_val
            if current_count >= target_g:
                idx_out += 1
                current_count = 0
            idx_in += 1

        elif mode == "non-greedy":
            deficiency = target_g - current_count
            if deficiency >= count_f / 2:
                current_count += count_f
                modification_transform[f_val] = g_val
                idx_in += 1
            else:
                idx_out += 1
                current_count = 0

    # Εφαρμογή του τελικού μετασχηματισμού
    modified_img = apply_hist_modification_transform(img_array, modification_transform)
    return modified_img

def perform_hist_eq(
    img_array: np.ndarray,
    mode: str
) -> np.ndarray:
    """
    Πραγματοποιεί εξισορρόπηση ιστογράμματος της εικόνας.

    Args:
        img_array (np.ndarray): Grayscale εικόνα εισόδου με τιμές [0,1]
        mode (str): "greedy", "non-greedy", ή "post-disturbance"

    Returns:
        np.ndarray: Ισορροπημένη εικόνα
    """

    # Ορίζουμε ισοκατανεμημένο ιστόγραμμα εξόδου
    unique_vals = sorted(list(calculate_hist_of_img(img_array, return_normalized=False).keys()))
    L = len(unique_vals)
    hist_ref = {lvl: 1/L for lvl in unique_vals}

    # Καλούμε τη γενική τροποποίηση ιστογράμματος
    equalized_img = perform_hist_modification(img_array, hist_ref, mode)
    return equalized_img

def perform_hist_matching(
    img_array: np.ndarray,
    img_array_ref: np.ndarray,
    mode: str
) -> np.ndarray:
    """
    Πραγματοποιεί αντιστοίχιση ιστογράμματος της εικόνας εισόδου προς την εικόνα αναφοράς.

    Args:
        img_array (np.ndarray): Grayscale εικόνα εισόδου με τιμές [0,1]
        img_array_ref (np.ndarray): Grayscale εικόνα αναφοράς με τιμές [0,1]
        mode (str): "greedy", "non-greedy", ή "post-disturbance"

    Returns:
        np.ndarray: Τελική εικόνα μετά την αντιστοίχιση
    """

    # Υπολογίζουμε το κανονικοποιημένο ιστόγραμμα της εικόνας αναφοράς
    hist_ref = calculate_hist_of_img(img_array_ref, return_normalized=True)

    # Καλούμε τη γενική τροποποίηση ιστογράμματος
    processed_img = perform_hist_modification(img_array, hist_ref, mode)
    return processed_img
