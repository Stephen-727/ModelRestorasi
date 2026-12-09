import streamlit as st
import base64
from PIL import Image
import io
import cv2
import torch
import torch.nn as nn
import numpy as np
import os
import mimetypes


# 1. KONFIGURASI WEB, DIREKTORI & MODEL

st.set_page_config(page_title="Restorasi & Pewarnaan Foto", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GAMBAR_HIASAN_1 = os.path.join(BASE_DIR, "HT.jpg")  # Kotak Paling Bawah
GAMBAR_HIASAN_2 = os.path.join(BASE_DIR, "bangunan-gedung-hitam-dan-putih.jpg")                         # Kotak Tengah
GAMBAR_HIASAN_3 = os.path.join(BASE_DIR, "pahlawanid.jpg")         # Kotak Paling Atas

# Fungsi bantu untuk mencari file .pth di dalam folder secara otomatis jika nama file berbeda
def get_model_path(folder_name, default_filename):
    folder_path = os.path.join(BASE_DIR, folder_name)
    exact_path = os.path.join(folder_path, default_filename)
    if os.path.exists(exact_path):
        return exact_path
    if os.path.isdir(folder_path):
        pth_files = [f for f in os.listdir(folder_path) if f.endswith(".pth")]
        if pth_files:
            # Prioritaskan file yang mengandung kata 'final' jika ada
            final_files = [f for f in pth_files if "final" in f.lower()]
            chosen = final_files[0] if final_files else sorted(pth_files)[-1]
            return os.path.join(folder_path, chosen)
    return exact_path

# Slide 1: Model 2 Tahapan 25 Epoch
S1_RESTORE_PATH = get_model_path("hasil_train7_restorasi_hd", "model_final_restorasi.pth")
S1_COLOR_PATH   = get_model_path("hasil_train7_pewarnaan_hd", "model_final_pewarnaan.pth")

# Slide 2: Model 1 Tahapan 25 Epoch
S2_E2E_PATH     = get_model_path("hasil1tahapan25", "model_final_end2end.pth")

# Slide 3: Model 2 Tahapan 50 Epoch
S3_RESTORE_PATH = get_model_path("hasil2tahapan50restorasi", "model_final_restorasi.pth")
S3_COLOR_PATH   = get_model_path("hasil2tahapan50pewarnaan", "model_final_pewarnaan.pth")

# Slide 4: Model 1 Tahapan 50 Epoch
S4_E2E_PATH     = get_model_path("hasil_train8_end2end", "model_final_end2end.pth")

SLIDE_TITLES = [
    "Model 2 Tahapan 25 Epoch",
    "Model 1 Tahapan 25 Epoch",
    "Model 2 Tahapan 50 Epoch",
    "Model 1 Tahapan 50 Epoch"
]

IMG_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# State Management
if "gambar_aktif" not in st.session_state:
    st.session_state.gambar_aktif = None
if "slide_idx" not in st.session_state:
    st.session_state.slide_idx = 0
if "hasil_slides" not in st.session_state:
    st.session_state.hasil_slides = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "info_p2_shown" not in st.session_state:
    st.session_state.info_p2_shown = False

def prev_slide():
    st.session_state.slide_idx = (st.session_state.slide_idx - 1) % 4

def next_slide():
    st.session_state.slide_idx = (st.session_state.slide_idx + 1) % 4

def kembali_ke_awal():
    st.session_state.gambar_aktif = None
    st.session_state.hasil_slides = None
    st.session_state.slide_idx = 0
    st.session_state.info_p2_shown = False
    st.session_state.uploader_key += 1

# Fungsi untuk membaca gambar PIL ke Base64 (Untuk hasil output)
def image_to_base64(img_pil):
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# Fungsi untuk membaca gambar LOKAL ke CSS Background
def get_bg_image_css(filepath):
    if os.path.exists(filepath):
        mime, _ = mimetypes.guess_type(filepath)
        if not mime:
            mime = "image/jpeg"
        with open(filepath, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        return f"background-image: url('data:{mime};base64,{b64}'); background-size: cover; background-position: center;"
    return ""


# 2. ARSITEKTUR MODEL & FUNGSI PEMROSESAN

class UNet(nn.Module):
    def __init__(self, out_channels=3):
        super(UNet, self).__init__()
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.InstanceNorm2d(out_c, affine=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.InstanceNorm2d(out_c, affine=True),
                nn.ReLU(inplace=True)
            )
        def up_block(in_c, out_c):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True)
            )

        self.enc1 = conv_block(1, 64)
        self.enc2 = conv_block(64, 128)
        self.enc3 = conv_block(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(256, 512)
        self.up3 = up_block(512, 256); self.dec3 = conv_block(512, 256)
        self.up2 = up_block(256, 128); self.dec2 = conv_block(256, 128)
        self.up1 = up_block(128, 64);  self.dec1 = conv_block(128, 64)
        self.final = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x); p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        e3 = self.enc3(p2); p3 = self.pool(e3)
        b = self.bottleneck(p3)
        d3 = self.up3(b)
        if d3.size() != e3.size(): d3 = torch.nn.functional.interpolate(d3, size=e3.shape[2:])
        d3 = torch.cat((e3, d3), dim=1); d3 = self.dec3(d3)
        d2 = self.up2(d3)
        if d2.size() != e2.size(): d2 = torch.nn.functional.interpolate(d2, size=e2.shape[2:])
        d2 = torch.cat((e2, d2), dim=1); d2 = self.dec2(d2)
        d1 = self.up1(d2)
        if d1.size() != e1.size(): d1 = torch.nn.functional.interpolate(d1, size=e1.shape[2:])
        d1 = torch.cat((e1, d1), dim=1); d1 = self.dec1(d1)
        return torch.sigmoid(self.final(d1))

def muat_bobot(model, path, missing_list):
    if os.path.exists(path):
        try:
            checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location=DEVICE)
        
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict) and "netG_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["netG_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    else:
        missing_list.append(path)
    model.eval()

@st.cache_resource
def load_all_models():
    # Inisialisasi model untuk 4 Slide
    s1_res = UNet(out_channels=1).to(DEVICE)
    s1_col = UNet(out_channels=3).to(DEVICE)
    s2_e2e = UNet(out_channels=3).to(DEVICE)
    s3_res = UNet(out_channels=1).to(DEVICE)
    s3_col = UNet(out_channels=3).to(DEVICE)
    s4_e2e = UNet(out_channels=3).to(DEVICE)
    
    missing_models = []
    
    muat_bobot(s1_res, S1_RESTORE_PATH, missing_models)
    muat_bobot(s1_col, S1_COLOR_PATH, missing_models)
    muat_bobot(s2_e2e, S2_E2E_PATH, missing_models)
    muat_bobot(s3_res, S3_RESTORE_PATH, missing_models)
    muat_bobot(s3_col, S3_COLOR_PATH, missing_models)
    muat_bobot(s4_e2e, S4_E2E_PATH, missing_models)
        
    if missing_models:
        st.warning(f"⚠️ Beberapa file model (.pth) belum ditemukan: {', '.join(missing_models)}. Memuat model tanpa bobot (hanya untuk testing UI).")
    
    return {
        "s1": (s1_res, s1_col),
        "s2": s2_e2e,
        "s3": (s3_res, s3_col),
        "s4": s4_e2e
    }

def tensor_ke_pil(tensor_out, w_ori, h_ori):
    out_np = (tensor_out.squeeze().cpu().numpy() * 255).astype(np.uint8)
    out_np = np.transpose(out_np, (1, 2, 0))
    out_final = cv2.resize(out_np, (w_ori, h_ori))
    return Image.fromarray(out_final)

def proses_semua_slide(img_pil, models):
    img_rgb = img_pil.convert("RGB")
    img_bgr_asli = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    h_ori, w_ori = img_bgr_asli.shape[:2]
    
    img_resized_bgr = cv2.resize(img_bgr_asli, (IMG_SIZE, IMG_SIZE))
    img_input_gray = cv2.cvtColor(img_resized_bgr, cv2.COLOR_BGR2GRAY)
    
    t_in = torch.from_numpy(img_input_gray).float().unsqueeze(0).unsqueeze(0).to(DEVICE) / 255.0

    with torch.no_grad():
        # Slide 1: Model 2 Tahapan 25 Epoch
        s1_res, s1_col = models["s1"]
        out_s1 = s1_col(s1_res(t_in))
        img_s1 = tensor_ke_pil(out_s1, w_ori, h_ori)

        # Slide 2: Model 1 Tahapan 25 Epoch
        s2_e2e = models["s2"]
        out_s2 = s2_e2e(t_in)
        img_s2 = tensor_ke_pil(out_s2, w_ori, h_ori)

        # Slide 3: Model 2 Tahapan 50 Epoch
        s3_res, s3_col = models["s3"]
        out_s3 = s3_col(s3_res(t_in))
        img_s3 = tensor_ke_pil(out_s3, w_ori, h_ori)

        # Slide 4: Model 1 Tahapan 50 Epoch
        s4_e2e = models["s4"]
        out_s4 = s4_e2e(t_in)
        img_s4 = tensor_ke_pil(out_s4, w_ori, h_ori)

    return [img_s1, img_s2, img_s3, img_s4]


# 3. ANTARMUKA PENGGUNA (UI) STREAMLIT & OVERLAY INFORMASI

st.markdown("""
<style>
.stApp { background-color: #ffffff; }
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
div[data-testid="stFileUploader"] {
    border: 2px dashed #7a1414; border-radius: 15px; padding: 15px; background-color: #fdfdfd;
}

/* Sistem Tombol & Layar Informasi Transparan */
.info-toggle-cb {
    display: none !important;
}
.btn-info-floating {
    position: fixed;
    top: 22px;
    right: 32px;
    z-index: 999990;
    background-color: #7a1414;
    color: #ffffff !important;
    padding: 10px 20px;
    border-radius: 30px;
    font-size: 1rem;
    font-weight: bold;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 8px;
    transition: transform 0.2s ease, background-color 0.2s ease;
    user-select: none;
    font-family: Arial, sans-serif;
}
.btn-info-floating:hover {
    background-color: #5a0e0e;
    transform: scale(1.05);
}
.info-overlay {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    background-color: rgba(0, 0, 0, 0.72);
    backdrop-filter: blur(2px);
    z-index: 999999;
    cursor: pointer;
    opacity: 1;
    visibility: visible;
    transition: opacity 0.25s ease, visibility 0.25s ease;
    font-family: Arial, sans-serif;
}
.info-toggle-cb:checked ~ .info-overlay {
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
}
/* Mode tertutup di awal tanpa atribut checked agar checkbox tidak dikunci oleh React */
.info-overlay.info-start-closed {
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
}
.info-toggle-cb:checked ~ .info-overlay.info-start-closed {
    opacity: 1;
    visibility: visible;
    pointer-events: auto;
}
.info-callout {
    position: absolute;
    color: #ffffff;
    pointer-events: none;
    max-width: 290px;
}
.info-box {
    background: rgba(122, 20, 20, 0.92);
    border: 2px solid #ffffff;
    border-radius: 14px;
    padding: 12px 16px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.45);
    font-size: 0.95rem;
    line-height: 1.45;
}
.info-box strong {
    display: block;
    font-size: 1.05rem;
    margin-bottom: 4px;
    color: #ffd700;
}
.info-arrow {
    font-size: 2.6rem;
    font-weight: bold;
    color: #ffd700;
    text-shadow: 0 3px 8px rgba(0,0,0,0.6);
    line-height: 1;
    display: block;
}
.ketuk-tutup-banner {
    position: absolute;
    bottom: 38px;
    left: 50%;
    transform: translateX(-50%);
    background-color: rgba(255, 255, 255, 0.95);
    color: #7a1414;
    padding: 12px 30px;
    border-radius: 40px;
    font-size: 1.15rem;
    font-weight: 800;
    box-shadow: 0 6px 20px rgba(0,0,0,0.5);
    pointer-events: none;
    letter-spacing: 0.5px;
    border: 2px solid #7a1414;
}
</style>
""", unsafe_allow_html=True)

models_dict = load_all_models()

if st.session_state.gambar_aktif is None:
    # OVERLAY INFORMASI HALAMAN PERTAMA (Muncul otomatis di awal)
    st.markdown("""
    <div>
        <input type="checkbox" id="info_toggle_p1" class="info-toggle-cb">
        <label for="info_toggle_p1" class="btn-info-floating" title="Klik untuk melihat informasi fungsi tombol">
            ℹ️ Informasi
        </label>
        <label for="info_toggle_p1" class="info-overlay">
            <!-- Petunjuk Tombol Informasi -->
            <div class="info-callout" style="top: 75px; right: 35px; text-align: right;">
                <span class="info-arrow" style="margin-right: 35px;">↑</span>
                <div class="info-box" style="text-align: left;">
                    <strong>Tombol Informasi</strong>
                    Klik tombol ini kapan saja untuk memunculkan kembali petunjuk fungsi tombol di halaman ini.
                </div>
            </div>
            <!-- Petunjuk Tombol Browse Files / Unggah Foto -->
            <div class="info-callout" style="top: 670px; left: 3%;">
                <span class="info-arrow" style="margin-left: 80px;">↑</span>
                <div class="info-box">
                    <strong>Tombol Unggah Foto (Upload)</strong>
                    Klik tombol <b>Upload</b> Pilih dan Masukan Foto Lama untuk direstorasi.
                </div>
            </div>
            <div class="ketuk-tutup-banner">
                Ketuk satu kali untuk menutup informasi
            </div>
        </label>
    </div>
    """, unsafe_allow_html=True)

    # TAMPILAN 1: BELUM ADA GAMBAR
    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown("<div style='margin-top:80px;'><h1 style='font-size:4.5rem; color:#222; margin-bottom:0; font-weight:900;'>Halo !!!<br>Coba Perbaiki Fotomu</h1><p style='font-size:2rem; color:#666; font-weight:bold; margin-top:10px; margin-bottom:40px;'>Perbaikan & Pewarnaan</p></div>", unsafe_allow_html=True)
        
        st.markdown("<h3 style='color:#7a1414;'>Restorasi gambarmu di sini:</h3>", unsafe_allow_html=True)
        file_awal = st.file_uploader("", type=["jpg", "jpeg", "png", "webp"], key=f"u1_{st.session_state.uploader_key}")
        if file_awal is not None:
            st.session_state.gambar_aktif = Image.open(file_awal)
            st.session_state.hasil_slides = None
            st.session_state.slide_idx = 0
            st.session_state.info_p2_shown = False
            st.rerun()
            
    with col2:
        bg_1 = get_bg_image_css(GAMBAR_HIASAN_1)
        bg_2 = get_bg_image_css(GAMBAR_HIASAN_2)
        bg_3 = get_bg_image_css(GAMBAR_HIASAN_3)

        st.markdown(f"""
        <div style="position:relative; width:350px; height:350px; margin-top:80px; margin-left:40px; font-family:Arial;">
            <div style="position:absolute; width:350px; height:350px; border-radius:20px; box-shadow:0 10px 20px rgba(0,0,0,0.2); background-color:#ff0000; {bg_1} transform:rotate(30deg); right:-30px; top:70px; z-index:1;"></div>
            <div style="position:absolute; width:350px; height:350px; border-radius:20px; box-shadow:0 10px 20px rgba(0,0,0,0.2); background-color:#ccff00; {bg_2} transform:rotate(18deg); right:15px; top:35px; z-index:2;"></div>
            <div style="position:absolute; width:350px; height:350px; border-radius:20px; box-shadow:0 10px 20px rgba(0,0,0,0.4); background-color:#7a1414; {bg_3} transform:rotate(8deg); right:60px; top:0; z-index:3; display:flex; align-items:center; justify-content:center; padding:30px; box-sizing:border-box;">
            </div>
        </div>
        """, unsafe_allow_html=True)

else:
    # TAMPILAN 2: GAMBAR SUDAH DIMASUKKAN (KIRI: INPUT TETAP + UPLOAD, KANAN: SLIDE MODEL)
    if st.session_state.hasil_slides is None:
        with st.spinner('Menjalankan 4 Model AI...'):
            hasil_list = proses_semua_slide(st.session_state.gambar_aktif, models_dict)
            st.session_state.hasil_slides = hasil_list

    # Pengaturan agar informasi muncul otomatis saat pertama kali masuk halaman kedua,
    # dan tetap bisa diklik kapan saja setelah foto baru dimasukkan atau slide berpindah.
    if not st.session_state.info_p2_shown:
        wrapper_tag = "div"
        cb_id_p2 = "info_toggle_p2_init"
        overlay_cls_p2 = "info-overlay"
        st.session_state.info_p2_shown = True
    else:
        wrapper_tag = "section"
        cb_id_p2 = "info_toggle_p2_sub"
        overlay_cls_p2 = "info-overlay info-start-closed"

    # OVERLAY INFORMASI HALAMAN KEDUA
    st.markdown(f"""
    <{wrapper_tag}>
        <input type="checkbox" id="{cb_id_p2}" class="info-toggle-cb">
        <label for="{cb_id_p2}" class="btn-info-floating" title="Klik untuk melihat informasi fungsi tombol">
            ℹ️ Informasi
        </label>
        <label for="{cb_id_p2}" class="{overlay_cls_p2}">
            <!-- Petunjuk Tombol Kembali (Back) -->
            <div class="info-callout" style="top: 75px; left: 35px; text-align: left;">
                <span class="info-arrow" style="margin-left: 35px;">↑</span>
                <div class="info-box" style="text-align: left;">
                    <strong>Tombol Kembali (Back)</strong>
                    Klik tombol ini untuk kembali ke halaman pertama.
                </div>
            </div>
            <!-- Petunjuk Tombol Informasi -->
            <div class="info-callout" style="top: 75px; right: 35px; text-align: right;">
                <span class="info-arrow" style="margin-right: 35px;">↑</span>
                <div class="info-box" style="text-align: left;">
                    <strong>Tombol Informasi</strong>
                    Klik tombol ini kapan saja untuk melihat kembali petunjuk penggunaan tombol.
                </div>
            </div>
            <!-- Petunjuk Tombol Masukan Gambar Selanjutnya -->
            <div class="info-callout" style="top: 520px; left: 7%;">
                <div class="info-box">
                    <strong>Tombol untuk memasukan Gambar Selanjutnya</strong>
                    Klik <b>Browse files</b> Masukan Foto lama selanjutnya untuk direstorasi.
                </div>
                <span class="info-arrow" style="margin-left: 110px;">↓</span>
            </div>
            <!-- Petunjuk Tombol Panah Kiri -->
            <div class="info-callout" style="top: 175px; left: 40%;">
                <div class="info-box" style="max-width: 220px;">
                    <strong>Tombol Slide Sebelumnya (◀)</strong>
                    Klik panah kiri untuk melihat hasil model pada slide sebelumnya.
                </div>
                <span class="info-arrow" style="margin-left: 85px;">↓</span>
            </div>
            <!-- Petunjuk Tombol Simpan Gambar (Hover) -->
            <div class="info-callout" style="top: 470px; left: 61%;">
                <span class="info-arrow" style="margin-left: 110px;">↑</span>
                <div class="info-box">
                    <strong>Tombol Simpan Gambar</strong>
                    Arahkan kursor (<i>hover</i>) ke tengah kotak hasil restorasi di atas, lalu klik tombol <b>Simpan Gambar</b> untuk mengunduh foto.
                </div>
            </div>
            <!-- Petunjuk Tombol Panah Kanan -->
            <div class="info-callout" style="top: 450px; right: 5%;">
                <span class="info-arrow" style="margin-left: 120px;">↑</span>
                <div class="info-box" style="max-width: 220px;">
                    <strong>Tombol Slide Selanjutnya (▶)</strong>
                    Klik panah kanan untuk melihat hasil model yang lainnya.
                </div>
            </div>
            <div class="ketuk-tutup-banner">
                Ketuk satu kali untuk menutup informasi
            </div>
        </label>
    </{wrapper_tag}>
    """, unsafe_allow_html=True)

    idx = st.session_state.slide_idx
    nama_model_aktif = SLIDE_TITLES[idx]
    img_ori_b64 = image_to_base64(st.session_state.gambar_aktif)
    img_out_b64 = image_to_base64(st.session_state.hasil_slides[idx])

    st.markdown("""
    <style>
    .box-title { text-align:center; color:#333; font-size:1.35rem; font-weight:bold; margin-bottom:15px; margin-top:15px; }
    .slide-badge { text-align:center; color:#7a1414; font-size:0.95rem; font-weight:700; margin-bottom:4px; margin-top:10px; }
    .box-hitam, .box-merah {
        width: 100%; max-width: 380px; height: 380px; border-radius: 20px; box-shadow: 0 10px 20px rgba(0,0,0,0.3);
        display: flex; justify-content: center; align-items: center; overflow: hidden; position: relative; margin: 0 auto;
    }
    .box-hitam { background-color: #1a1a1a; }
    .box-merah { background-color: #7a1414; }
    .box-hitam img, .box-merah img { max-width: 100%; max-height: 100%; object-fit: contain; }
    .hover-merah {
        position: absolute; top: 0; left: 0; width: 100%; height: 100%;
        background-color: rgba(0,0,0,0.6); display: flex; justify-content: center; align-items: center;
        opacity: 0; transition: opacity 0.3s ease;
    }
    .box-merah:hover .hover-merah { opacity: 1; }
    .btn-download {
        background-color: white; color: #7a1414 !important; padding: 12px 25px; border-radius: 30px;
        font-size: 1.2rem; font-weight: bold; text-decoration: none; box-shadow: 0 5px 15px rgba(0,0,0,0.4);
        transition: transform 0.2s; cursor: pointer;
    }
    .btn-download:hover { transform: scale(1.05); }
    .upload-caption {
        text-align: center; color: #333; font-size: 1.05rem; font-weight: 600;
        margin-top: 20px; margin-bottom: 8px;
    }

    /* Styling tombol navigasi slide kiri & kanan (mendukung semua versi Streamlit) */
    div.stButton > button,
    div[data-testid="stButton"] > button {
        background-color: #7a1414 !important;
        color: #ffffff !important;
        border-radius: 50% !important;
        width: 50px !important;
        height: 50px !important;
        font-size: 1.4rem !important;
        font-weight: bold !important;
        border: none !important;
        box-shadow: 0 4px 10px rgba(0,0,0,0.25) !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        margin: 0 auto !important;
    }
    div.stButton > button:hover,
    div[data-testid="stButton"] > button:hover {
        background-color: #5a0e0e !important;
        color: #ffffff !important;
        transform: scale(1.05) !important;
    }

    /* Styling khusus Tombol Back di pojok kiri atas */
    .st-key-btn_back,
    div[data-testid="stElementContainer"]:has(.back-btn-anchor) + div[data-testid="stElementContainer"],
    div.element-container:has(.back-btn-anchor) + div.element-container {
        position: fixed !important;
        top: 22px !important;
        left: 32px !important;
        z-index: 999990 !important;
        width: auto !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    .st-key-btn_back button,
    div[data-testid="stElementContainer"]:has(.back-btn-anchor) + div[data-testid="stElementContainer"] button,
    div.element-container:has(.back-btn-anchor) + div.element-container button {
        position: fixed !important;
        top: 22px !important;
        left: 32px !important;
        z-index: 999990 !important;
        background-color: #7a1414 !important;
        color: #ffffff !important;
        width: auto !important;
        height: auto !important;
        min-height: 0 !important;
        padding: 10px 22px !important;
        border-radius: 30px !important;
        font-size: 1rem !important;
        font-weight: bold !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3) !important;
        border: none !important;
        cursor: pointer !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 8px !important;
        transition: transform 0.2s ease, background-color 0.2s ease !important;
    }
    .st-key-btn_back button p,
    div[data-testid="stElementContainer"]:has(.back-btn-anchor) + div[data-testid="stElementContainer"] button p,
    div.element-container:has(.back-btn-anchor) + div.element-container button p {
        color: #ffffff !important;
        font-size: 1rem !important;
        font-weight: bold !important;
        margin: 0 !important;
    }
    .st-key-btn_back button:hover,
    div[data-testid="stElementContainer"]:has(.back-btn-anchor) + div[data-testid="stElementContainer"] button:hover,
    div.element-container:has(.back-btn-anchor) + div.element-container button:hover {
        background-color: #5a0e0e !important;
        color: #ffffff !important;
        transform: scale(1.05) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # Tombol Kembali (Back) diletakkan di bagian atas halaman kedua dan diposisikan di pojok kiri atas
    st.markdown('<div class="back-btn-anchor"></div>', unsafe_allow_html=True)
    st.button("⬅ Kembali", key="btn_back", on_click=kembali_ke_awal)

    col_kiri, col_kanan = st.columns([1, 1.25])

    # KOLOM KIRI: Foto Asli User (Tetap) & Upload Gambar Selanjutnya di Bawahnya
    with col_kiri:
        st.markdown(f"""
        <div class="slide-badge">&nbsp;</div>
        <div class="box-title" style="margin-top:0;">Foto Asli User</div>
        <div class="box-hitam">
            <img src="data:image/png;base64,{img_ori_b64}" alt="Foto Asli">
        </div>
        <div class="upload-caption">Masukan gambar selanjutnya</div>
        """, unsafe_allow_html=True)

        _, sub_up, _ = st.columns([0.1, 0.8, 0.1])
        with sub_up:
            file_baru = st.file_uploader(
                "Masukan gambar selanjutnya",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"u2_{st.session_state.uploader_key}",
                label_visibility="collapsed"
            )
            if file_baru is not None:
                st.session_state.gambar_aktif = Image.open(file_baru)
                st.session_state.hasil_slides = None
                st.session_state.uploader_key += 1
                st.rerun()

    # KOLOM KANAN: Navigasi Kiri-Kanan & Output Slide Model
    with col_kanan:
        st.markdown(f"""
        <div class="slide-badge">Slide {idx + 1} / 4</div>
        <div class="box-title" style="margin-top:0;">{nama_model_aktif}</div>
        """, unsafe_allow_html=True)

        col_btn_kiri, col_box_out, col_btn_kanan = st.columns([0.15, 0.7, 0.15])

        with col_btn_kiri:
            st.markdown("<div style='margin-top: 165px;'></div>", unsafe_allow_html=True)
            st.button("◀", key="btn_prev", on_click=prev_slide, help="Slide Sebelumnya")

        with col_box_out:
            nama_file_unduh = nama_model_aktif.lower().replace(" ", "_") + ".png"
            st.markdown(f"""
            <div class="box-merah">
                <img src="data:image/png;base64,{img_out_b64}" alt="{nama_model_aktif}">
                <div class="hover-merah">
                    <a href="data:image/png;base64,{img_out_b64}" download="{nama_file_unduh}" class="btn-download">Simpan Gambar</a>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_btn_kanan:
            st.markdown("<div style='margin-top: 165px;'></div>", unsafe_allow_html=True)
            st.button("▶", key="btn_next", on_click=next_slide, help="Slide Selanjutnya")