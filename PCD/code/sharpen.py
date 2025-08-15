import cv2
import numpy as np
import sys

def help_menu():
    print("--Usage--")
    print("NOTE: Tekan 'x' untuk keluar dari jendela gambar")
    print("Edge Enhancement:")
    print("   $ python Sharpen.py --edge_enhance /path/to/image.jpg")
    print("Sharpen (normal):")
    print("   $ python Sharpen.py /path/to/image.jpg")
    print("Excessive Sharpen:")
    print("   $ python Sharpen.py --excessive /path/to/image.jpg")
    print("Smooth dengan slider interaktif:")
    print("   $ python Sharpen.py --smooth /path/to/image.jpg")
    print("Tampilkan menu bantuan:")
    print("   $ python Sharpen.py --help")

def display_loop(img):
    resized = cv2.resize(img, (800, 600))
    while True:
        cv2.imshow("Output", resized)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('x') or key == 27:
            break
    cv2.destroyAllWindows()

def display_loop_two(original, processed):
    original = cv2.resize(original, (500, 300))
    processed = cv2.resize(processed, (500, 300))

    toggle = False
    while True:
        if toggle:
            cv2.imshow("Output", processed)
        else:
            cv2.imshow("Output", original)

        key = cv2.waitKey(0)
        if key == ord('x') or key == 27:
            break
        toggle = not toggle

    cv2.destroyAllWindows()

def output(img, kernel_sharpen):
    output_img = cv2.filter2D(img, -1, kernel_sharpen)
    display_loop_two(img, output_img)


def sharpen(path):
    img = cv2.imread(path)
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    output(img, kernel)

def excessive(path):
    img = cv2.imread(path)
    kernel = np.array([[ 1,  1,  1],
                       [ 1, -7,  1],
                       [ 1,  1,  1]])
    output(img, kernel)

def edge_enhance(path):
    img = cv2.imread(path)
    kernel = np.array([[-1, -1, -1, -1, -1],
                       [-1,  2,  2,  2, -1],
                       [-1,  2,  8,  2, -1],
                       [-1,  2,  2,  2, -1],
                       [-1, -1, -1, -1, -1]]) / 8.0
    output(img, kernel)

def smooth_interactive(path):
    img = cv2.imread(path)
    if img is None:
        print("Gagal membaca gambar.")
        return

    def nothing(x):
        pass

    cv2.namedWindow("Smoothing Control")
    cv2.createTrackbar("Blur Level", "Smoothing Control", 1, 50, nothing)

    while True:
        blur_level = cv2.getTrackbarPos("Blur Level", "Smoothing Control")
        k = max(1, blur_level)
        if k % 2 == 0:
            k += 1

        smoothed = cv2.GaussianBlur(img, (k, k), 0)


        resized = cv2.resize(smoothed, (400, 200))
        cv2.imshow("Smoothing Control", resized)

        key = cv2.waitKey(1)
        if key == ord('x'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        help_menu()
        sys.exit(-1)

    args = sys.argv[1:]

    if "--help" in args:
        help_menu()
        sys.exit(0)

    if "--smooth" in args:
        path = args[1] if args[0] == "--smooth" else args[0]
        smooth_interactive(path)
    elif "--excessive" in args:
        path = args[1] if args[0] == "--excessive" else args[0]
        excessive(path)
    elif "--edge_enhance" in args:
        path = args[1] if args[0] == "--edge_enhance" else args[0]
        edge_enhance(path)
    elif len(args) == 1:
        sharpen(args[0])
    else:
        help_menu()
