from __future__ import annotations

import cv2

import numpy as np

def extract_region(image, center, size):
    y, x = center
    h, w = size
    start_x = max(x - w // 2, 0)
    start_y = max(y - h // 2, 0)
    end_x = min(x + w // 2, image.shape[1])
    end_y = min(y + h // 2, image.shape[0])
    new_w = end_x - start_x
    new_h = end_y - start_y
    if new_w % 2 != 0:
        if new_w < size[0] and start_x == 0:
            end_x -= 1
        if new_w < size[0] and end_x == image.shape[1]:
            start_x += 1
    if new_h % 2 != 0:
        if new_h < size[1] and start_y == 0:
            end_y -= 1
        if new_h < size[1] and end_y == image.shape[0]:
            start_y += 1
    return image[start_y:end_y, start_x:end_x], start_x, start_y, end_x, end_y

def guided_filter(I, p, r, eps):
    I = I.astype(np.float32)
    p = p.astype(np.float32)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, (r, r))
    mean_p = cv2.boxFilter(p, cv2.CV_32F, (r, r))
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, (r, r))
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, (r, r))
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (r, r))
    return mean_a * I + mean_b

def rolling_guidance_filter(image, r, eps, iterations):
    current = image
    for _ in range(iterations):
        current = guided_filter(current, image, r, eps)
    return current

def cluster_localization(segmented_image, seed_point):
    _, labels = cv2.connectedComponents(segmented_image)
    x, y = seed_point[0], seed_point[1]
    target_label = labels[y, x]
    mask = np.zeros_like(segmented_image)
    mask[labels == target_label] = 255
    return cv2.bitwise_and(segmented_image, segmented_image, mask=mask)

def canny_detect(image, seed_point):
    edges = cv2.Canny(image, threshold1=50, threshold2=150)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    has_closed_loop = False
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        area = cv2.contourArea(contour)
        if perimeter > 0 and area > 0:
            has_closed_loop = True
            break
    if not has_closed_loop:
        return np.zeros_like(image)
    canny_mask = np.zeros_like(image)
    cv2.drawContours(canny_mask, contours, -1, color=255, thickness=cv2.FILLED)
    difference = cv2.absdiff(edges, canny_mask)
    if np.count_nonzero(difference) == 0 and has_closed_loop != 0:
        return np.zeros_like(image)
    return cluster_localization(canny_mask, seed_point=seed_point)

def region_growing(image, seed, threshold=10, *, signed_intensity=False):
    height, width = image.shape
    segmented = np.zeros_like(image, dtype=np.uint8)
    x_seed, y_seed = seed
    seed_intensity = image[y_seed, x_seed]
    if signed_intensity:
        # NumPy 2 keeps Python-int minus uint8 in uint8, wrapping negative
        # differences. Explicit signed arithmetic restores |I-I_seed|.
        # False retains the historical path for reproducibility.
        seed_intensity = int(seed_intensity)
    pixels_to_check = [(y_seed, x_seed)]
    segmented[y_seed, x_seed] = 255
    while pixels_to_check:
        y, x = pixels_to_check.pop(0)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = y + dy, x + dx
            if 0 <= ny < height and 0 <= nx < width:
                if (
                    segmented[ny, nx] == 0
                    and abs(int(image[ny, nx]) - seed_intensity) < threshold
                ):
                    segmented[ny, nx] = 255
                    pixels_to_check.append((ny, nx))
    return segmented

def preprocess(image, seed_point, *, signed_intensity=False):
    rgf_image = rolling_guidance_filter(image, 8, 0.01, 4)
    reconstructed = cv2.convertScaleAbs(rgf_image)
    segmented = region_growing(reconstructed, seed_point, threshold=20, signed_intensity=signed_intensity)
    filled = cv2.morphologyEx(
        segmented, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8),
    )
    canny_mask = canny_detect(reconstructed, seed_point=seed_point)
    added = canny_mask + filled
    return np.where(added > 1, 255, added)

def MDA(image, mask, size=(40, 40), *, signed_intensity=False):
    result = np.zeros_like(mask)
    if len(np.unique(mask)) == 1:
        return result
    num_labels, _, _, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8,
    )
    for index in range(1, num_labels):
        center = centroids[index]
        center = (int(center[1]), int(center[0]))
        region, start_x, start_y, end_x, end_y = extract_region(
            image, center, size,
        )
        refined = preprocess(
            region, seed_point=(center[1] - start_x, center[0] - start_y),
            signed_intensity=signed_intensity,
        )
        result[start_y:end_y, start_x:end_x] = refined
    return result
