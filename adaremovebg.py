from flask import Flask, render_template, request, redirect, url_for
import pickle
import numpy as np
import cv2
from rembg import remove
from PIL import Image
import io
import os
from datetime import datetime
import requests

app = Flask(__name__)

# Load model yang telah disimpan
with open('model/model_ketebalan.pkl', 'rb') as f:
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

def add_white_background(img):
    """Fungsi untuk menambahkan latar belakang putih pada gambar."""
    white_bg = Image.new("RGB", img.size, (255, 255, 255))  # Latar belakang putih
    white_bg.paste(img, mask=img.split()[3])  # Gunakan alpha channel sebagai mask
    return white_bg

def enhance_saturation(img, enhancement_factor=1.5):
    """Fungsi untuk meningkatkan saturasi gambar."""
    img = img.convert("RGB")
    img_np = np.array(img)
    img_hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    img_hsv[..., 1] = np.clip(img_hsv[..., 1] * enhancement_factor, 0, 255)  # Tingkatkan saturasi
    enhanced_img_np = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
    return Image.fromarray(enhanced_img_np)

def auto_crop_and_remove_background(image_path, saturation_factor=1.5):
    """Fungsi untuk menghapus latar belakang, memotong objek, dan meningkatkan saturasi."""
    # Buka gambar
    img = Image.open(image_path)

    # Konversi gambar ke format RGBA jika belum dalam format tersebut
    if img.mode != 'RGBA':
        img = img.convert('RGBA')

    # Menghapus latar belakang dari gambar
    image_data = np.array(img)  # Mengkonversi gambar ke numpy array
    output_image = remove(image_data)  # Hapus latar belakang

    # Konversi hasil ke gambar
    output_img = Image.fromarray(output_image)

    # Dapatkan bounding box dari area yang tidak transparan
    bbox = output_img.getbbox()

    # Potong gambar menggunakan bounding box
    if bbox:
        cropped_img = output_img.crop(bbox)
        # Tingkatkan saturasi setelah latar belakang dihapus
        saturated_img = enhance_saturation(cropped_img, enhancement_factor=saturation_factor)
        # Tambahkan latar belakang putih
        saturated_img = add_white_background(saturated_img)
        return img, output_img, saturated_img
    else:
        return img, output_img, None

def calculate_average_rgb(image):
    avg_color_per_row = np.average(image, axis=0)
    avg_color = np.average(avg_color_per_row, axis=0)
    return avg_color

def hitung_piksel_tepi(img):
    # Konversi gambar ke grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Preprocessing: Gaussian blur untuk mengurangi noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Penajaman citra (Sharpening)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened_img = cv2.filter2D(blurred, -1, sharpen_kernel)
    
    # Deteksi tepi dengan Canny
    canny_edges = cv2.Canny(sharpened_img, 20, 100)
    
    # Hitung jumlah piksel tepi
    num_edge_pixels = np.sum(canny_edges == 255)
    
    return num_edge_pixels, canny_edges

def proses_gambar(img):
    _, img_encoded = cv2.imencode('.jpg', img)
    img_bytes = img_encoded.tobytes()

    # Panggil fungsi auto_crop_and_remove_background
    img_original, img_no_bg, saturated_img = auto_crop_and_remove_background(io.BytesIO(img_bytes), saturation_factor=1.5)

    if saturated_img is None:
        return None  # Jika tidak ada hasil setelah cropping

    img_no_bg = np.array(saturated_img.convert("RGB"))
    img_no_bg = cv2.cvtColor(img_no_bg, cv2.COLOR_RGB2BGR)
    denoised_img = cv2.fastNlMeansDenoisingColored(img_no_bg, None, 10, 10, 10, 21)

    average_rgb = calculate_average_rgb(denoised_img)

    gray_img = cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2GRAY)
    sharpened_img = cv2.filter2D(img_no_bg, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    kernel = np.ones((5, 5), np.uint8)
    eroded_img = cv2.erode(img_no_bg, kernel, iterations=1)
    sharpened_eroded_img = cv2.erode(sharpened_img, kernel, iterations=1)
    num_edge_pixels, canny_edges = hitung_piksel_tepi(sharpened_eroded_img)

    return average_rgb, num_edge_pixels, img_no_bg, denoised_img, canny_edges, gray_img, sharpened_img, eroded_img, sharpened_eroded_img

@app.route('/', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        # Ambil file yang diunggah
        file = request.files['image']
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

        # Simpan gambar asli untuk digunakan di semua route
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
    average_rgb, _, img_no_bg, denoised_img, _, _, _, _, _ = proses_gambar(img)

    input_data_ketebalan = np.array([[average_rgb[2], average_rgb[1], average_rgb[0]]])
    ketebalan_prediction = model_ketebalan.predict(input_data_ketebalan)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = 'static/outputs'
    os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, f'original_img_{timestamp}.jpg'), img)
    cv2.imwrite(os.path.join(output_dir, f'img_no_bg_{timestamp}.jpg'), img_no_bg)
    cv2.imwrite(os.path.join(output_dir, f'denoised_img_{timestamp}.jpg'), denoised_img)
    
    send_to_esp32(ketebalan_prediction[0])
    return render_template('result_ketebalan.html',
                           average_rgb=average_rgb,
                           ketebalan_prediction=ketebalan_prediction[0],
                           original_img=f'outputs/original_img_{timestamp}.jpg',
                           img_no_bg=f'outputs/img_no_bg_{timestamp}.jpg',
                           denoised_img=f'outputs/denoised_img_{timestamp}.jpg')

@app.route('/cek_kebersihan', methods=['POST'])
def cek_kebersihan(img):
    _, num_noda, img_no_bg, denoised_img, canny_edges, gray_img, sharpened_img, eroded_img, sharpened_eroded_img = proses_gambar(img)

    input_data_kebersihan = np.array([[num_noda]])
    kebersihan_prediction = model_kebersihan.predict(input_data_kebersihan)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = 'static/outputs'
    os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, f'original_img_{timestamp}.jpg'), img)
    cv2.imwrite(os.path.join(output_dir, f'img_no_bg_{timestamp}.jpg'), img_no_bg)
    cv2.imwrite(os.path.join(output_dir, f'denoised_img_{timestamp}.jpg'), denoised_img)
    cv2.imwrite(os.path.join(output_dir, f'gray_img_{timestamp}.jpg'), gray_img)
    cv2.imwrite(os.path.join(output_dir, f'sharpened_img_{timestamp}.jpg'), sharpened_img)
    cv2.imwrite(os.path.join(output_dir, f'eroded_img_{timestamp}.jpg'), eroded_img)
    cv2.imwrite(os.path.join(output_dir, f'sharpened_eroded_img_{timestamp}.jpg'), sharpened_eroded_img)
    cv2.imwrite(os.path.join(output_dir, f'canny_edges_{timestamp}.jpg'), canny_edges)

    send_to_esp32(kebersihan_prediction[0])
    return render_template('result_kebersihan.html',
                           num_noda=num_noda,
                           kebersihan_prediction=kebersihan_prediction[0],
                           original_img=f'outputs/original_img_{timestamp}.jpg',
                           img_no_bg=f'outputs/img_no_bg_{timestamp}.jpg',
                           gray_img=f'outputs/gray_img_{timestamp}.jpg',
                           sharpened_img=f'outputs/sharpened_img_{timestamp}.jpg',
                           eroded_img=f'outputs/eroded_img_{timestamp}.jpg',
                           sharpened_eroded_img=f'outputs/sharpened_eroded_img_{timestamp}.jpg',
                           canny_edges=f'outputs/canny_edges_{timestamp}.jpg')

@app.route('/cek_grade', methods=['POST'])
def cek_grade(img):
    average_rgb, num_noda, img_no_bg, denoised_img,  canny_edges, gray_img, sharpened_img, eroded_img, sharpened_eroded_img = proses_gambar(img)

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
