#coding=utf-8
from __future__ import division
from __future__ import unicode_literals

import cv2
import numpy as np
from numpy.fft import fft2, ifft2
from matplotlib.pyplot import imshow, show, subplot, gray, title, axis, figure
from matplotlib.widgets import Slider
from PIL import Image
from sys import argv

_gmax_for_update = None
_ax5_for_update = None
_fig_for_update = None
_threshold_slider_global = None
# ---------------------------------------------------------

def gaussianfilter(im_float):
    """
    Menghaluskan gambar menggunakan filter Gaussian yang telah ditentukan melalui FFT.
    """
    b = np.array([[2, 4,  5,  2,  2],
                  [4, 9,  12, 9,  4],
                  [5, 12, 15, 12, 5],
                  [4, 9,  12, 9,  4],
                  [2, 4,  5,  4,  2]]) / 156.0 

    kernel_fft = np.zeros(im_float.shape)
    kernel_fft[:b.shape[0], :b.shape[1]] = b

    fim = fft2(im_float)
    fkernel = fft2(kernel_fft) 

    fil_im = ifft2(fim * fkernel)

    return np.abs(fil_im) 

def findinggradient(im_float):
    """
    Menghitung magnitudo dan fase gradien gambar menggunakan operator Sobel melalui FFT.
    """
    op1 = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]]) 
    op2 = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]]) 

    kernel1_fft = np.zeros(im_float.shape)
    kernel1_fft[:op1.shape[0], :op1.shape[1]] = op1
    kernel1_fft = fft2(kernel1_fft)

    kernel2_fft = np.zeros(im_float.shape)
    kernel2_fft[:op2.shape[0], :op2.shape[1]] = op2
    kernel2_fft = fft2(kernel2_fft)

    fim = fft2(im_float)
    Gx = np.real(ifft2(kernel1_fft * fim))
    Gy = np.real(ifft2(kernel2_fft * fim))

    G_magnitude = np.sqrt(Gx**2 + Gy**2)
    Theta_phase = (np.arctan2(Gy, Gx) * 180 / np.pi) % 360 
    
    return G_magnitude, Theta_phase

def nonmax_suppression(det, phase):
    """
    Melakukan non-maximum suppression untuk menipiskan tepi.
    """
    gmax = np.zeros(det.shape)
    
    for i in range(1, det.shape[0] - 1):
        for j in range(1, det.shape[1] - 1):
            current_phase = phase[i, j]
            
          
            if (current_phase < 22.5 or current_phase >= 337.5) or \
               (current_phase >= 157.5 and current_phase < 202.5):
                neighbor1, neighbor2 = det[i, j+1], det[i, j-1]
           
            elif (current_phase >= 22.5 and current_phase < 67.5) or \
                 (current_phase >= 202.5 and current_phase < 247.5):
                neighbor1, neighbor2 = det[i-1, j+1], det[i+1, j-1]
        
            elif (current_phase >= 67.5 and current_phase < 112.5) or \
                 (current_phase >= 247.5 and current_phase < 292.5):
                neighbor1, neighbor2 = det[i-1, j], det[i+1, j]
            
            elif (current_phase >= 112.5 and current_phase < 157.5) or \
                 (current_phase >= 292.5 and current_phase < 337.5):
                neighbor1, neighbor2 = det[i-1, j-1], det[i+1, j+1]
            else: 
                neighbor1, neighbor2 = 0, 0

            if det[i, j] >= neighbor1 and det[i, j] >= neighbor2:
                gmax[i, j] = det[i, j]
           
           
    return gmax

def double_thresholding(im_suppressed, lo_ratio, hi_ratio):
    """
    Menerapkan thresholding ganda untuk mengidentifikasi piksel tepi kuat dan lemah.
    Mengembalikan citra dengan nilai untuk tepi kuat, tepi lemah, dan bukan tepi,
    serta daftar koordinat piksel tepi kuat.
    """
    mmax = np.max(im_suppressed)
    if mmax == 0: 
        return np.zeros(im_suppressed.shape), []

    lo_abs_thresh = lo_ratio * mmax
    hi_abs_thresh = hi_ratio * mmax

   
    STRONG_EDGE_VAL = 1.0
    WEAK_EDGE_VAL = 0.5 
    NON_EDGE_VAL = 0.0

    thres_im = np.full(im_suppressed.shape, NON_EDGE_VAL)
    strong_pixels_coords = []

    for i in range(im_suppressed.shape[0]):
        for j in range(im_suppressed.shape[1]):
            px_val = im_suppressed[i, j]
            if px_val >= hi_abs_thresh:
                thres_im[i, j] = STRONG_EDGE_VAL
                strong_pixels_coords.append((i, j))
            elif px_val >= lo_abs_thresh: 
                thres_im[i, j] = WEAK_EDGE_VAL
    
    return thres_im, strong_pixels_coords

class EdgeTracker: 
    """
    Melakukan pelacakan tepi menggunakan hysteresis untuk menghubungkan piksel tepi lemah
    ke piksel tepi kuat.
    """
    def __init__(self, thresholded_image_tuple):
        self.im_final_edges = thresholded_image_tuple[0].copy() 
        strong_pixels = thresholded_image_tuple[1] 

        self.rows, self.cols = self.im_final_edges.shape
        
      
        self.neighbor_dr = [-1, -1, -1,  0,  0,  1,  1,  1]
        self.neighbor_dc = [-1,  0,  1, -1,  1, -1,  0,  1]

        queue = list(strong_pixels) 
        
     
        head = 0
        while head < len(queue):
            curr_r, curr_c = queue[head]
            head += 1

            for i in range(8): # Iterasi ke 8 tetangga
                nr, nc = curr_r + self.neighbor_dr[i], curr_c + self.neighbor_dc[i]

                if self._is_valid(nr, nc) and self.im_final_edges[nr, nc] == 0.5:
                    self.im_final_edges[nr, nc] = 1.0 
                    queue.append((nr, nc)) 

        self.im_final_edges[self.im_final_edges == 0.5] = 0.0

    def _is_valid(self, r, c):
        """Cek apakah koordinat (r, c) berada dalam batas gambar."""
        return 0 <= r < self.rows and 0 <= c < self.cols

    def get_final_edges(self):
        return self.im_final_edges

def update_plot(slider_val): # Mengganti nama fungsi agar lebih jelas
    """
    Callback function untuk slider. Memperbarui plot deteksi tepi berdasarkan nilai slider.
    """
    global _gmax_for_update, _ax5_for_update, _fig_for_update # Akses variabel global

    if any(v is None for v in [_gmax_for_update, _ax5_for_update, _fig_for_update]):
        print("Error: Variabel global untuk fungsi update belum diinisialisasi dengan benar.")
        return

    low_thresh_r = slider_val # Nilai dari slider adalah rasio threshold bawah (0-1)
    
    # Hitung rasio threshold atas, misal: atas = 2 * bawah
    high_thresh_r = low_thresh_r * 2.0
    
    # Pastikan high_thresh_r tidak melebihi 1.0
    high_thresh_r = min(high_thresh_r, 1.0)
    
    # Pastikan juga high_thresh_r tidak lebih kecil dari low_thresh_r
    if high_thresh_r < low_thresh_r:
         high_thresh_r = low_thresh_r

    # 1. Double Thresholding
    thresholded_img_tuple = double_thresholding(_gmax_for_update, low_thresh_r, high_thresh_r)
    
    # 2. Edge Tracking (Hysteresis)
    tracker = EdgeTracker(thresholded_img_tuple)
    final_edges_img = tracker.get_final_edges()
    
    # Update plot di ax5
    _ax5_for_update.clear() # Bersihkan konten subplot sebelumnya
    _ax5_for_update.imshow(final_edges_img, cmap='gray')
    _ax5_for_update.axis('off')
    _ax5_for_update.set_title(f'Deteksi Tepi (Lo: {low_thresh_r:.2f}, Hi: {high_thresh_r:.2f})')
    
    if _fig_for_update:
        _fig_for_update.canvas.draw_idle() # Gambar ulang figure

if __name__ == '__main__':
    if len(argv) < 2:
        print(f"Penggunaan: python {argv[0]} <path_ke_file_gambar>")
        exit()

    image_path = argv[1]

    try:
        # Buka gambar dan konversi ke grayscale (Luminance)
        img_pil = Image.open(image_path).convert('L')
        img_original_uint8 = np.array(img_pil) # tipe data uint8, rentang 0-255
        img_original_float = img_original_uint8.astype(float) / 255.0 # Normalisasi ke 0-1 untuk pemrosesan
    except FileNotFoundError:
        print(f"Error: File gambar '{image_path}' tidak ditemukan.")
        exit()
    except Exception as e:
        print(f"Error saat membuka atau memproses gambar: {e}")
        exit()

    
    img_smoothed_float = gaussianfilter(img_original_float)

    
    gradient_magnitude_float, gradient_phase_float = findinggradient(img_smoothed_float)
    
   
    _gmax_for_update = nonmax_suppression(gradient_magnitude_float, gradient_phase_float)

    
    _fig_for_update = figure(figsize=(18, 12)) # Ukuran figure disesuaikan
    gray() # Set colormap default ke gray

    # Plot 1: Gambar Asli
    ax1 = subplot(2, 3, 1)
    imshow(img_original_uint8) 
    axis('off'); title('Gambar Asli')

    # Plot 2: Setelah Filter Gaussian
    ax2 = subplot(2, 3, 2)
    imshow(img_smoothed_float) 
    axis('off'); title('Setelah Filter Gaussian')

    # Plot 3: Magnitudo Gradien
    ax3 = subplot(2, 3, 3)
    imshow(gradient_magnitude_float)
    axis('off'); title('Magnitudo Gradien')

    # Plot 4: Setelah Non-Maximum Suppression
    ax4 = subplot(2, 3, 4)
    imshow(_gmax_for_update) # Hasil NMS juga float
    axis('off'); title('Setelah Non-Maximum Suppression')

    # Plot 5: Hasil Deteksi Tepi Interaktif (Implementasi Sendiri)
    _ax5_for_update = subplot(2, 3, 5)
    
    initial_slider_val = 0.05  # Nilai awal untuk rasio threshold bawah slider
    initial_low_r = initial_slider_val
    initial_high_r = min(initial_low_r * 2.0, 1.0)
    if initial_high_r < initial_low_r: initial_high_r = initial_low_r

    initial_thres_tuple = double_thresholding(_gmax_for_update, initial_low_r, initial_high_r)
    initial_edge_tracker = EdgeTracker(initial_thres_tuple)
    initial_final_edges = initial_edge_tracker.get_final_edges()
    
    _ax5_for_update.imshow(initial_final_edges)
    _ax5_for_update.axis('off')
    _ax5_for_update.set_title(f'Deteksi Tepi (Lo: {initial_low_r:.2f}, Hi: {initial_high_r:.2f})')

    # Plot 6: Hasil OpenCV Canny sebagai Perbandingan
    ax6 = subplot(2, 3, 6)
   
    cv2_canny_low_thresh = 50  
    cv2_canny_high_thresh = 150 
    opencv_edges = cv2.Canny(img_original_uint8, cv2_canny_low_thresh, cv2_canny_high_thresh)
    imshow(opencv_edges)
    axis('off'); title(f'OpenCV Canny ({cv2_canny_low_thresh},{cv2_canny_high_thresh})')

   
    _fig_for_update.subplots_adjust(bottom=0.18, top=0.95, left=0.05, right=0.95, hspace=0.3) 

    slider_ax_pos = [0.25, 0.06, 0.5, 0.03] # Posisi sumbu slider: [kiri, bawah, lebar, tinggi]
    slider_axis = _fig_for_update.add_axes(slider_ax_pos, facecolor='lightyellow')
    
    _threshold_slider_global = Slider(
        ax=slider_axis,
        label='Rasio Thr. Bawah', 
        valmin=0.01,  
        valmax=0.5,   
        valinit=initial_slider_val,
        valstep=0.01  
    )
    _threshold_slider_global.on_changed(update_plot) 

    show()