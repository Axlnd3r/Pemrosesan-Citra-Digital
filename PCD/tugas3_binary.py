# import cv2 as cv
# import numpy as np

# # Fungsi untuk menggambar grid di atas gambar
# def draw_grid(image, cell_size=50, color=(100, 100, 100), thickness=1):
#     img_color = cv.cvtColor(image.copy(), cv.COLOR_GRAY2BGR)
#     h, w = image.shape[:2]
#     for y in range(0, h, cell_size):
#         cv.line(img_color, (0, y), (w, y), color, thickness)
#     for x in range(0, w, cell_size):
#         cv.line(img_color, (x, 0), (x, h), color, thickness)
#     return img_color

# # Gambar input
# input_image = np.array(([
#     [0, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255],
#     [255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255],
#     [255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255],
#     [0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
#     [0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
#     [0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
#     [0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0],
#     [0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 0],
#     [0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 0],
#     [0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 0]
# ]), dtype="uint8")

# # Daftar kernel (structuring elements)
# kernels = [
#     np.array([[0, 0, 0], 
#               [0, 1, 1], 
#               [0, 1, -1]], dtype="int"),

#     np.array([[0, 0, 0], 
#               [1, 1, 0], 
#               [-1, 1, 0]], dtype="int"),

#     np.array([[0, 1, -1], 
#               [0, 1, 1], 
#               [0, 0, 0]], dtype="int"),
              
#     np.array([[-1, 1, 0], 
#               [1, 1, 0], 
#               [0, 0, 0]], dtype="int"),
# ]

# # Hit-or-miss untuk setiap kernel
# hitmiss_results = []
# for kernel in kernels:
#     result = cv.morphologyEx(input_image, cv.MORPH_HITMISS, kernel)
#     hitmiss_results.append(result)

# # Gabungkan semua hasil hit-or-miss dengan OR
# output_image = hitmiss_results[0]
# for i in range(1, len(hitmiss_results)):
#     output_image = cv.bitwise_or(output_image, hitmiss_results[i])

# # Perbesar gambar
# scale = 50
# input_resized = cv.resize(input_image, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
# output_resized = cv.resize(output_image, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)

# # Tambahkan grid ke input dan output
# input_grid = draw_grid(input_resized, cell_size=scale)
# output_grid = draw_grid(output_resized, cell_size=scale)

# # Visualisasi kernel pertama
# kernel_vis = (kernels[0] + 1) * 127  # -1, 0, 1 => 0, 127, 254
# kernel_vis = np.uint8(kernel_vis)
# kernel_vis = cv.resize(kernel_vis, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
# kernel_grid = draw_grid(kernel_vis, cell_size=scale)

# # Tampilkan gambar
# cv.imshow("Original with Grid", input_grid)
# cv.moveWindow("Original with Grid", 0, 100)

# cv.imshow("Hit-or-Miss with Grid", output_grid)
# cv.moveWindow("Hit-or-Miss with Grid", 600, 100)

# cv.imshow("Kernel 1 with Grid", kernel_grid)
# cv.moveWindow("Kernel 1 with Grid", 0, 0)

# cv.waitKey(0)
# cv.destroyAllWindows()

import numpy as np
import scipy.ndimage as ndimage

# Gambar input (18x12)
input_image = np.array([
    [0, 255, 255, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255],
    [255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255],
    [255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255],
    [0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
    [0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
    [0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
    [0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0],
    [0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 0],
    [0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 0],
    [0, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 0]
], dtype="uint8")

# Normalisasi gambar ke biner (0 dan 1)
binary_image = (input_image / 255).astype(np.uint8)

# Daftar structuring elements untuk deteksi sudut
kernels = [
    np.array([[0, 0, 0], 
              [0, 1, 1], 
              [0, 1, -1]], dtype="int"),  # Sudut kiri bawah
    np.array([[0, 0, 0], 
              [1, 1, 0], 
              [-1, 1, 0]], dtype="int"),  # Sudut kanan bawah
    np.array([[0, 1, -1], 
              [0, 1, 1], 
              [0, 0, 0]], dtype="int"),  # Sudut kiri atas
    np.array([[-1, 1, 0], 
              [1, 1, 0], 
              [0, 0, 0]], dtype="int"),  # Sudut kanan atas
]

# Fungsi Hit-or-Miss
def hit_or_miss(image, se):
    # Erosi untuk foreground (SE = 1)
    se_foreground = se == 1
    hit = ndimage.binary_erosion(image, structure=se_foreground)
    
    # Erosi untuk background (SE = 0) pada komplemen gambar
    se_background = se == 0
    image_complement = 1 - image
    miss = ndimage.binary_erosion(image_complement, structure=se_background)
    
    # Hasil Hit-or-Miss (AND antara hit dan miss)
    result = hit & miss
    return result.astype(np.uint8)

# Menggabungkan hasil Hit-or-Miss dari semua kernel
combined_result = np.zeros_like(binary_image, dtype=np.uint8)
for i, kernel in enumerate(kernels):
    result = hit_or_miss(binary_image, kernel)
    combined_result = combined_result | result  # Operasi OR untuk menggabungkan
    print(f"\nHasil Hit-or-Miss dengan Kernel {i+1} (deteksi sudut):")
    print(kernel)
    print("\nHasil:")
    print(result * 255)  # Menampilkan dalam skala 0-255

# Mengembalikan hasil gabungan ke skala 0-255
combined_result = combined_result * 255

# Menampilkan hasil gabungan
print("\nHasil Gabungan Deteksi Titik Sudut (dari semua kernel):")
print(combined_result)
