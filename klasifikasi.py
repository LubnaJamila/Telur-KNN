from flask import Flask, render_template, request, redirect, url_for
import pickle
import numpy as np
import cv2
from rembg import remove
from PIL import Image
import io
import os
from datetime import datetime
import serial  # Untuk komunikasi serial
import time

app = Flask(__name__)

# Load model yang telah disimpan
with open('model/model_ketebalan.pkl', 'rb') as f:
    model_ketebalan = pickle.load(f)

with open('model/model_noda2.pkl', 'rb') as f:
    model_kebersihan = pickle.load(f)

# Inisialisasi komunikasi serial dengan Arduino (sesuaikan port dengan yang digunakan)
arduino = serial.Serial(port='COM3', baudrate=9600, timeout=.1)

def send_to_arduino(grade):
    """Fungsi untuk mengirim grade ke Arduino."""
    arduino.write(bytes(grade + '\n', 'utf-8'))
    time.sleep(1)

# Fungsi untuk menghitung rata-rata nilai RGB
def calculate_average_rgb(image):
    avg_color_per_row = np.average(image, axis=0)
    avg_color = np.average(avg_color_per_row, axis=0)
    return avg_color

# Fungsi untuk menghitung jumlah noda
def hitung_noda(img):
    sharpen_kernel = np.array([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]])
    sharpened_img = cv2.filter2D(img, -1, sharpen_kernel)
    gray = cv2.cvtColor(sharpened_img, cv2.COLOR_BGR2GRAY)
    canny_edges = cv2.Canny(gray, threshold1=100, threshold2=200)
    num_labels, _ = cv2.connectedComponents(canny_edges)
    num_noda = num_labels - 1  # Mengurangi 1 untuk menghilangkan latar belakang
    return num_noda, canny_edges

# Fungsi untuk memproses gambar
def proses_gambar(img):
    # Konversi gambar menjadi format bytes
    _, img_encoded = cv2.imencode('.jpg', img)
    img_bytes = img_encoded.tobytes()

    # Hapus background
    output_image = remove(img_bytes)

    # Konversi kembali dari bytes ke gambar
    output_image = Image.open(io.BytesIO(output_image)).convert("RGBA")

    # Buat background putih
    white_background = Image.new("RGBA", output_image.size, (255, 255, 255, 255))

    # Tempelkan gambar hasil remove pada background putih
    white_background.paste(output_image, (0, 0), output_image)

    # Ubah kembali ke format OpenCV (BGR)
    img_no_bg = np.array(white_background.convert("RGB"))
    img_no_bg = cv2.cvtColor(img_no_bg, cv2.COLOR_RGB2BGR)

    # Non-Local Means Denoising
    denoised_img = cv2.fastNlMeansDenoisingColored(img_no_bg, None, 10, 10, 10, 21)

    # Hitung jumlah noda dan citra deteksi tepi menggunakan gambar asli
    num_noda, canny_edges = hitung_noda(img_no_bg)

    # Hitung rata-rata RGB
    average_rgb = calculate_average_rgb(denoised_img)

    # Proses tambahan: Grayscale, Sharpening, Erosi, dan gabungan Sharpening + Erosi
    gray_img = cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2GRAY)

    # Sharpening
    sharpen_kernel = np.array([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]])
    sharpened_img = cv2.filter2D(img_no_bg, -1, sharpen_kernel)

    # Erosi
    kernel = np.ones((5, 5), np.uint8)
    eroded_img = cv2.erode(img_no_bg, kernel, iterations=1)

    # Gabungan Sharpening + Erosi
    sharpened_eroded_img = cv2.erode(sharpened_img, kernel, iterations=1)

    return average_rgb, num_noda, img_no_bg, denoised_img, canny_edges, gray_img, sharpened_img, eroded_img, sharpened_eroded_img

@app.route('/', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        # Ambil file yang diunggah
        file = request.files['image']
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

        # Proses gambar
        average_rgb, num_noda, img_no_bg, denoised_img, canny_edges, gray_img, sharpened_img, eroded_img, sharpened_eroded_img = proses_gambar(img)

        # Buat array input untuk klasifikasi ketebalan (menggunakan RGB)
        input_data_ketebalan = np.array([[average_rgb[2], average_rgb[1], average_rgb[0]]])  # (R, G, B)

        # Buat array input untuk klasifikasi kebersihan (menggunakan jumlah noda)
        input_data_kebersihan = np.array([[num_noda]])  # (Jumlah Noda)

        # Klasifikasi ketebalan
        ketebalan_prediction = model_ketebalan.predict(input_data_ketebalan)

        # Klasifikasi kebersihan
        kebersihan_prediction = model_kebersihan.predict(input_data_kebersihan)

        # Tentukan Grade berdasarkan hasil klasifikasi
        if ketebalan_prediction[0] == 'Tebal' and kebersihan_prediction[0] == 'Bersih':
            grade = 'Grade A'
        elif ketebalan_prediction[0] == 'Tebal' and kebersihan_prediction[0] == 'Sedikit Kotor':
                grade = 'Grade B'
        elif ketebalan_prediction[0] == 'Tebal' and kebersihan_prediction[0] == 'Kotor':
                grade = 'Grade C'
        elif ketebalan_prediction[0] == 'Sedang' and kebersihan_prediction[0] == 'Bersih':
                grade = 'Grade B'
        elif ketebalan_prediction[0] == 'Sedang' and kebersihan_prediction[0] == 'Sedikit Kotor':
                grade = 'Grade B'
        elif ketebalan_prediction[0] == 'Sedang' and kebersihan_prediction[0] == 'Kotor':
                grade = 'Grade C'
        elif ketebalan_prediction[0] == 'Kotor' and kebersihan_prediction[0] == 'Bersih':
                grade = 'Grade C'
        elif ketebalan_prediction[0] == 'Kotor' and kebersihan_prediction[0] == 'Sedikit Kotor':
                grade = 'Grade C'
        elif ketebalan_prediction[0] == 'Kotor' and kebersihan_prediction[0] == 'Kotor':
                grade = 'Grade C'
        else:
                grade = 'Grade C'

        # Kirim grade ke Arduino
        send_to_arduino(grade)

        # Simpan gambar dengan timestamp untuk ditampilkan
        output_dir = 'static/outputs'
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Simpan gambar yang diproses
        cv2.imwrite(os.path.join(output_dir, f'img_no_bg_{timestamp}.jpg'), img_no_bg)
        cv2.imwrite(os.path.join(output_dir, f'denoised_img_{timestamp}.jpg'), denoised_img)
        cv2.imwrite(os.path.join(output_dir, f'gray_img_{timestamp}.jpg'), gray_img)
        cv2.imwrite(os.path.join(output_dir, f'sharpened_img_{timestamp}.jpg'), sharpened_img)
        cv2.imwrite(os.path.join(output_dir, f'eroded_img_{timestamp}.jpg'), eroded_img)
        cv2.imwrite(os.path.join(output_dir, f'sharpened_eroded_img_{timestamp}.jpg'), sharpened_eroded_img)
        cv2.imwrite(os.path.join(output_dir, f'canny_edges_{timestamp}.jpg'), canny_edges)

        return render_template('result.html',
                               average_rgb=average_rgb,
                               num_noda=num_noda,
                               ketebalan_prediction=ketebalan_prediction[0],
                               kebersihan_prediction=kebersihan_prediction[0],
                               grade=grade,
                               img_no_bg=f'outputs/img_no_bg_{timestamp}.jpg',
                               denoised_img=f'outputs/denoised_img_{timestamp}.jpg',
                               gray_img=f'outputs/gray_img_{timestamp}.jpg',
                               sharpened_img=f'outputs/sharpened_img_{timestamp}.jpg',
                               eroded_img=f'outputs/eroded_img_{timestamp}.jpg',
                               sharpened_eroded_img=f'outputs/sharpened_eroded_img_{timestamp}.jpg',
                               canny_edges=f'outputs/canny_edges_{timestamp}.jpg')
    return render_template('upload.html')

if __name__ == '__main__':
    app.run(debug=True)
