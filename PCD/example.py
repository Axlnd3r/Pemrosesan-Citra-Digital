import cv2 as cv
import numpy as np

# Fungsi untuk menggambar grid di atas gambar
def draw_grid(image, cell_size=50, color=(100, 100, 100), thickness=1):
    img_color = cv.cvtColor(image.copy(), cv.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    for y in range(0, h, cell_size):
        cv.line(img_color, (0, y), (w, y), color, thickness)
    for x in range(0, w, cell_size):
        cv.line(img_color, (x, 0), (x, h), color, thickness)
    return img_color

# Gambar input
input_image = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0],
    [0, 0, 255, 255, 255, 255, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0],
    [0, 0, 255, 255, 255, 255, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0],
    [0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0],
    [0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0],
    [0, 0, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0],
    [0, 0, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0],
    [0, 0, 0, 255, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0],
    [0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0],
    [0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0],
    [0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0],
    [0, 0, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
], dtype="uint8")

# Ubah ke citra biner 0 dan 1
input_bin = (input_image // 255).astype(np.uint8)

# Daftar kernel (structuring elements)
kernels = [
    np.array([[-1, 1, -1],
              [0, 1, 1],
              [0, 0, -1]], dtype="int"),

    np.array([[-1, 1, -1],
              [1, 1, 0],
              [-1, 0, 0]], dtype="int"),

    np.array([[-1, 0, 0],
              [1, 1, 0],
              [-1, 1, -1]], dtype="int"),
    
    np.array([[0, 0, -1],
              [0, 1, 1],
              [-1, 1, -1]], dtype="int")
]

# Hit-or-miss untuk setiap kernel
hitmiss_results = []
for kernel in kernels:
    result = cv.morphologyEx(input_bin, cv.MORPH_HITMISS, kernel)
    result = result * 255  # Ubah jadi 0 atau 255 agar terlihat
    hitmiss_results.append(result)

# Gabungkan semua hasil hit-or-miss dengan operasi OR
output_image = hitmiss_results[0]
for i in range(1, len(hitmiss_results)):
    output_image = cv.bitwise_or(output_image, hitmiss_results[i])

# Perbesar gambar untuk visualisasi
scale = 50
input_resized = cv.resize(input_image, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
output_resized = cv.resize(output_image, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)

# Tambahkan grid
input_grid = draw_grid(input_resized, cell_size=scale)
output_grid = draw_grid(output_resized, cell_size=scale)

# Visualisasi kernel pertama
kernel_vis = (kernels[0] + 1) * 127  # -1 → 0, 0 → 127, 1 → 254
kernel_vis = np.uint8(kernel_vis)
kernel_vis = cv.resize(kernel_vis, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
kernel_grid = draw_grid(kernel_vis, cell_size=scale)

# Tampilkan gambar
cv.imshow("Original with Grid", input_grid)
cv.moveWindow("Original with Grid", 0, 100)

cv.imshow("Hit-or-Miss with Grid", output_grid)
cv.moveWindow("Hit-or-Miss with Grid", 600, 100)

cv.imshow("Kernel 1 with Grid", kernel_grid)
cv.moveWindow("Kernel 1 with Grid", 0, 0)

cv.waitKey(0)
cv.destroyAllWindows()
