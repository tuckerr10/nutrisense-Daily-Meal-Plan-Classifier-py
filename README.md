# 🥗 NutriSense: Daily Meal Plan Classifier

**NutriSense** adalah aplikasi web interaktif berbasis **Jaringan Syaraf Tiruan (Artificial Neural Network)** yang bertugas sebagai *Dokter Gizi AI* pribadi Anda. Aplikasi ini tidak sekadar menghitung kalori, melainkan memproses korelasi multi-dimensi dari 5 makronutrisi harian (Kalori, Gula, Serat, Protein, Lemak) untuk mengklasifikasikan tingkat kesehatan pola makan Anda dalam sehari.

Dibangun dengan **Python** dan **Streamlit**, NutriSense menerapkan dua arsitektur Machine Learning secara *from scratch* (tanpa menggunakan library ML instan seperti Scikit-Learn atau TensorFlow) demi menunjukkan transparansi matematis yang sesungguhnya.

---

## ✨ Fitur Utama

- 🧠 **Dual-Layer Neural Architecture:** Memadukan Jaringan **Adaline** (sebagai *Linear Early-Filter*) dan **Backpropagation MLP 5-8-3** (sebagai *Deep Non-Linear Classifier*).
- 📊 **Mathematical Calculation Trace:** Mendobrak stigma *Black Box AI*. NutriSense menampilkan secara eksplisit setiap jejak perkalian matriks bobot ($W$), Bias, dan penerapan fungsi aktivasi *Sigmoid* secara langsung di UI.
- 🥘 **Database Ekstensif (60+ Menu):** Terintegrasi dengan puluhan menu makanan Nusantara (Nasi Padang, Rawon, Sate Kambing) hingga hidangan Internasional (English Breakfast, Sushi, Lasagna) yang dipisah otomatis berdasarkan waktu makan (Sarapan, Siang, Malam).
- 🎨 **Modern & Minimalist UI:** Dibangun dengan filosofi *clean design*, menggunakan tipografi `Inter`, *custom CSS*, dan navigasi *Sidebar* yang sangat intuitif.

---

## ⚙️ Arsitektur Jaringan Syaraf Tiruan

### 1. Tahap 1: Evaluasi Linear Harian (Adaline)
Berperan sebagai "Satpam Gerbang Depan". Model ini menggunakan fungsi aktivasi *Bipolar (Signum)*. Hanya mengevaluasi 3 fitur fundamental (Total Kalori, Gula, Serat). Apabila asupan gula terlalu ekstrem, Adaline akan langsung memberikan sinyal **-1 (Gagal Filter)**.

### 2. Tahap 2: Klasifikasi Mendalam (Backpropagation)
Berperan sebagai "Dokter Spesialis". Model ini mengolah 5 fitur agregat harian (Kalori, Gula, Serat, Protein, Lemak) ke dalam susunan matriks:
- **Input Layer:** 5 Node
- **Hidden Layer:** 8 Node dengan aktivasi *Sigmoid*
- **Output Layer:** 3 Node target (Sangat Sehat, Cukup Sehat, Tidak Sehat)
Sistem menggunakan *Gradient Descent* dan *Chain Rule* untuk memodifikasi matriks bobotnya secara mandiri selama 15.000 iterasi (*Epochs*).

---

## 🚀 Cara Menjalankan Aplikasi Lokal

Pastikan Anda memiliki Python 3.9+ terinstal di sistem Anda.

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/tuckerr10/nutrisense-Daily-Meal-Plan-Classifier-py.git
   cd nutrisense-Daily-Meal-Plan-Classifier-py
   ```

2. **Buat dan aktifkan Virtual Environment (Direkomendasikan):**
   ```bash
   python -m venv .venv
   
   # Windows:
   .venv\Scripts\activate
   # Mac/Linux:
   source .venv/bin/activate
   ```

3. **Instal *dependencies*:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan Aplikasi:**
   ```bash
   streamlit run app.py
   ```
   Aplikasi akan otomatis terbuka di browser pada alamat `http://localhost:8501`.

---

## 📂 Struktur Direktori

```text
📦 nutrisense
 ┣ 📂 data
 ┃ ┗ 📜 food_dataset.py   # Dataset makanan (Sarapan, Siang, Malam) & Logika Normalisasi RDA
 ┣ 📂 models
 ┃ ┣ 📜 adaline.py        # Algoritma Adaline Network (from scratch)
 ┃ ┗ 📜 backprop.py       # Algoritma Backpropagation MLP (from scratch)
 ┣ 📂 utils
 ┃ ┗ 📜 visualizer.py     # Logika Plotting Matplotlib untuk grafik MSE & Heatmap Bobot W1
 ┣ 📜 app.py              # File utama Controller & UI (Streamlit)
 ┣ 📜 requirements.txt    # Daftar dependencies (streamlit, numpy, pandas, matplotlib)
 ┗ 📜 README.md
```

---

## 💡 Contoh Studi Kasus Pengujian
Pilih kombinasi berikut di Sidebar untuk menguji seberapa cerdas model Backpropagation:

- **Sangat Sehat:** Oatmeal Chia Seed (Sarapan), Dada Ayam & Brokoli (Siang), Ikan Bakar & Bayam (Malam).
- **Tidak Sehat (Junk Food Habit):** Pancake Syrup (Sarapan), Burger & Kentang Goreng (Siang), Bebek Goreng (Malam). Mesin akan mendeteksi defisit serat dan lonjakan lemak jenuh secara otomatis!

---
*Dibuat untuk keperluan evaluasi Akademis dan Presentasi Pemrosesan Jaringan Syaraf Tiruan.*
*© 2026 | Moh Frendy Aprianto*
