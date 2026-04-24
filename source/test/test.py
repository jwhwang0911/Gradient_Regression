import numpy as np
import pywt
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

def fill_zero_with_wavelet_2d(image, wavelet='db1', level=2):
    mask = (image == 0)
    if not np.any(mask):
        return image

    image_filled = image.copy()
    coeffs = pywt.wavedec2(image_filled, wavelet=wavelet, level=level)
    cA, *details = coeffs

    x, y = np.indices(cA.shape)
    rec = pywt.waverec2([cA] + details, wavelet=wavelet)
    downsampled = rec[::2**level, ::2**level]
    valid = (downsampled != 0)
    coords = np.column_stack((x[valid], y[valid]))
    values = cA[valid]
    full_coords = np.column_stack((x.ravel(), y.ravel()))
    cA_filled = griddata(coords, values, full_coords, method='nearest').reshape(cA.shape)

    coeffs_filled = [cA_filled] + details
    return pywt.waverec2(coeffs_filled, wavelet=wavelet)[:image.shape[0], :image.shape[1]]

def fill_zero_rgb(image_rgb, wavelet='db1', level=2):
    filled = np.zeros_like(image_rgb)
    for c in range(3):
        filled[:, :, c] = fill_zero_with_wavelet_2d(image_rgb[:, :, c], wavelet, level)
    return filled

# ==== Example ====
# Generate test RGB image with holes as 0
np.random.seed(1)
img_rgb = np.random.rand(128, 128, 3)
mask = np.random.rand(128, 128) < 0.1
for c in range(3):
    img_rgb[:, :, c][mask] = 0.0

# Fill zeros
img_filled_rgb = fill_zero_rgb(img_rgb)

# Visualization
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(img_rgb)
plt.title("Original RGB with Zeros")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(np.clip(img_filled_rgb, 0, 1))
plt.title("Wavelet Filled RGB")
plt.axis('off')
plt.show()
