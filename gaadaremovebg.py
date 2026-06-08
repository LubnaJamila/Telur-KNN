from flask import Flask, render_template, request
import pickle
import numpy as np
import cv2
import os
from datetime import datetime
import requests

app = Flask(__name__)

# Load model yang telah disimpan
with open('model/model_ketebalan2.pkl', 'rb') as f:
    model_ketebalan = pickle.load(f)

with open('model/model_noda2.pkl', 'rb') as f:
    model_kebersihan = pickle.load(f)

# IP address ESP32
ESP32_IP = 'http://10.10.9.165'  # Sesuaikan dengan IP ESP32 Anda

def send_to_esp32(msg):
    """Fungsi untuk mengirim msg ke ESP32 via HTTP."""
    try:
        url = f"{ESP32_IP}/receive_message"
        response = requests.post(url, data={'msg': msg})
        if response.status_code == 200:
            print(f"Berhasil mengirim: {msg}")
        else:
            print(f"Gagal mengirim pesan. Status: {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"Error: {str(e)}")

def calculate_average_rgb(image):
    avg_color_per_row = np.average(image, axis=0)
    avg_color = np.average(avg_color_per_row, axis=0)
    return avg_color

def hitung_piksel_tepi(img):
    """Fungsi untuk menghitung jumlah piksel tepi."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened_img = cv2.filter2D(blurred, -1, sharpen_kernel)
    canny_edges = cv2.Canny(sharpened_img, 20, 100)
    num_edge_pixels = np.sum(canny_edges == 255)
    return num_edge_pixels, canny_edges

def proses_gambar(img):
    """Fungsi untuk memproses gambar tanpa menghapus latar belakang."""
    denoised_img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 10, 21)
    average_rgb = calculate_average_rgb(denoised_img)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened_img = cv2.filter2D(img, -1, sharpen_kernel)
    kernel = np.ones((5, 5), np.uint8)
    eroded_img = cv2.erode(img, kernel, iterations=1)
    sharpened_eroded_img = cv2.erode(sharpened_img, kernel, iterations=1)
    num_edge_pixels, canny_edges = hitung_piksel_tepi(img)

    return average_rgb, num_edge_pixels, img, denoised_img, canny_edges, gray_img, sharpened_img, eroded_img, sharpened_eroded_img

@app.route('/', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        file = request.files['image']
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        original_img = img.copy()

        if 'cek_ketebalan' in request.form:
            return cek_ketebalan(original_img)
        elif 'cek_kebersihan' in request.form:
            return cek_kebersihan(original_img)
        elif 'cek_grade' in request.form:
            return cek_grade(original_img)

    return render_template('upload.html')

@app.route('/cek_ketebalan', methods=['POST'])
def cek_ketebalan(img):
    average_rgb, _, _, denoised_img, _, _, _, _, _ = proses_gambar(img)
    input_data_ketebalan = np.array([[average_rgb[2], average_rgb[1], average_rgb[0]]])
    ketebalan_prediction = model_ketebalan.predict(input_data_ketebalan)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = 'static/outputs'
    os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, f'original_img_{timestamp}.jpg'), img)
    cv2.imwrite(os.path.join(output_dir, f'denoised_img_{timestamp}.jpg'), denoised_img)
    
    send_to_esp32(ketebalan_prediction[0])
    return render_template('result_ketebalan.html',
                           average_rgb=average_rgb,
                           ketebalan_prediction=ketebalan_prediction[0],
                           original_img=f'outputs/original_img_{timestamp}.jpg',
                           denoised_img=f'outputs/denoised_img_{timestamp}.jpg')

@app.route('/cek_kebersihan', methods=['POST'])
def cek_kebersihan(img):
    _, num_noda, _, denoised_img, canny_edges, gray_img, sharpened_img, eroded_img, sharpened_eroded_img = proses_gambar(img)
    input_data_kebersihan = np.array([[num_noda]])
    kebersihan_prediction = model_kebersihan.predict(input_data_kebersihan)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = 'static/outputs'
    os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, f'original_img_{timestamp}.jpg'), img)
    cv2.imwrite(os.path.join(output_dir, f'denoised_img_{timestamp}.jpg'), denoised_img)
    cv2.imwrite(os.path.join(output_dir, f'canny_edges_{timestamp}.jpg'), canny_edges)

    send_to_esp32(kebersihan_prediction[0])
    return render_template('result_kebersihan.html',
                           num_noda=num_noda,
                           kebersihan_prediction=kebersihan_prediction[0],
                           original_img=f'outputs/original_img_{timestamp}.jpg',
                           denoised_img=f'outputs/denoised_img_{timestamp}.jpg',
                           canny_edges=f'outputs/canny_edges_{timestamp}.jpg')

@app.route('/cek_grade', methods=['POST'])
def cek_grade(img):
    average_rgb, num_noda, _, denoised_img, canny_edges, gray_img, sharpened_img, eroded_img, sharpened_eroded_img = proses_gambar(img)
    input_data_ketebalan = np.array([[average_rgb[2], average_rgb[1], average_rgb[0]]])
    ketebalan_prediction = model_ketebalan.predict(input_data_ketebalan)
    input_data_kebersihan = np.array([[num_noda]])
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

    send_to_esp32(f"Grade: {grade}, Ketebalan: {ketebalan_prediction[0]}, Kebersihan: {kebersihan_prediction[0]}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = 'static/outputs'
    os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, f'original_img_{timestamp}.jpg'), img)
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
                            original_img=f'outputs/original_img_{timestamp}.jpg',
                            img_no_bg=f'outputs/img_no_bg_{timestamp}.jpg',
                            denoised_img=f'outputs/denoised_img_{timestamp}.jpg',
                            gray_img=f'outputs/gray_img_{timestamp}.jpg',
                            sharpened_img=f'outputs/sharpened_img_{timestamp}.jpg',
                            eroded_img=f'outputs/eroded_img_{timestamp}.jpg',
                            sharpened_eroded_img=f'outputs/sharpened_eroded_img_{timestamp}.jpg',
                            canny_edges=f'outputs/canny_edges_{timestamp}.jpg')
if __name__ == '__main__':
    app.run(debug=True)
