import numpy as np

# ============================================================
# DATASET MAKANAN - NutriSense (VERSI POLA MAKAN HARIAN)
# Fitur: [Total Kalori, Total Gula(g), Total Serat(g), Total Protein(g), Total Lemak(g)]
# Semua nilai dinormalisasi berdasarkan Rekomendasi Asupan Harian (RDA)
# Skala: Kalori/2500, Gula/100, Serat/40, Protein/100, Lemak/100
# ============================================================

def get_breakfast_db():
    return {
        "Pilih Kustom / Kosong": [0.0, 0.0, 0.0, 0.0, 0.0],
        # Makanan Sehat (Diet / Berserat Tinggi)
        "Telur Rebus (2 Butir) & Apel": [200.0, 10.0, 4.0, 12.0, 10.0],
        "Smoothie Bayam Pisang": [150.0, 5.0, 6.0, 3.0, 1.0],
        "Oatmeal Chia Seed & Almond": [250.0, 2.0, 10.0, 8.0, 12.0],
        # Makanan Indonesia
        "Bubur Ayam": [350.0, 2.0, 2.0, 12.0, 10.0],
        "Nasi Uduk & Telur Balado": [500.0, 5.0, 3.0, 15.0, 20.0],
        "Lontong Sayur": [450.0, 6.0, 4.0, 10.0, 18.0],
        "Nasi Kuning": [480.0, 4.0, 3.0, 14.0, 15.0],
        "Nasi Goreng Kampung": [550.0, 3.0, 2.0, 12.0, 22.0],
        "Bubur Kacang Hijau": [280.0, 20.0, 5.0, 8.0, 6.0],
        "Ketoprak": [450.0, 8.0, 4.0, 15.0, 25.0],
        "Serabi (2 Buah)": [200.0, 15.0, 1.0, 4.0, 8.0],
        "Nasi Pecel": [400.0, 5.0, 8.0, 14.0, 18.0],
        # Makanan Luar Negeri
        "Oatmeal & Pisang": [350.0, 12.0, 8.0, 10.0, 5.0],
        "Roti Gandum Selai Kacang": [400.0, 8.0, 6.0, 14.0, 18.0],
        "Pancake dengan Sirup Maple": [450.0, 20.0, 2.0, 8.0, 15.0],
        "Cereal & Susu": [300.0, 15.0, 3.0, 8.0, 4.0],
        "Avocado Toast": [320.0, 2.0, 9.0, 7.0, 22.0],
        "English Breakfast": [800.0, 6.0, 5.0, 35.0, 55.0],
        "Croissant & Kopi Susu": [380.0, 10.0, 1.0, 6.0, 20.0],
        "Greek Yogurt & Berries": [200.0, 15.0, 3.0, 12.0, 4.0],
        "Waffles with Butter & Syrup": [500.0, 25.0, 2.0, 6.0, 22.0],
        "Bagel with Cream Cheese": [350.0, 4.0, 2.0, 10.0, 14.0]
    }

def get_lunch_db():
    return {
        "Pilih Kustom / Kosong": [0.0, 0.0, 0.0, 0.0, 0.0],
        # Makanan Sehat (Diet / Berserat Tinggi)
        "Dada Ayam Panggang & Brokoli": [350.0, 2.0, 8.0, 35.0, 10.0],
        "Salad Quinoa & Edamame": [300.0, 3.0, 12.0, 15.0, 8.0],
        "Sup Tahu Bening & Nasi Merah": [320.0, 2.0, 6.0, 15.0, 5.0],
        # Makanan Indonesia
        "Nasi Padang (Rendang)": [800.0, 4.0, 3.0, 25.0, 35.0],
        "Soto Ayam + Nasi": [500.0, 2.0, 1.5, 20.0, 12.0],
        "Gado-Gado": [450.0, 10.0, 12.0, 18.0, 15.0],
        "Ayam Geprek + Nasi": [750.0, 4.0, 2.0, 25.0, 40.0],
        "Mie Ayam": [500.0, 5.0, 3.0, 15.0, 18.0],
        "Rawon Daging + Nasi": [650.0, 3.0, 2.0, 30.0, 25.0],
        "Mie Goreng Jawa": [550.0, 8.0, 3.0, 14.0, 20.0],
        "Ayam Bakar Taliwang + Nasi": [700.0, 5.0, 2.0, 35.0, 28.0],
        "Sate Kambing (10 Tusuk) + Nasi": [850.0, 12.0, 1.0, 40.0, 50.0],
        "Sayur Asem & Ikan Asin + Nasi": [400.0, 4.0, 4.0, 15.0, 10.0],
        "Bakso Urat": [450.0, 2.0, 1.0, 25.0, 20.0],
        # Makanan Luar Negeri
        "Burger & Kentang Goreng": [850.0, 10.0, 4.0, 22.0, 45.0],
        "Pizza (2 Potong)": [550.0, 6.0, 3.0, 20.0, 22.0],
        "Spaghetti Bolognese": [600.0, 8.0, 4.0, 22.0, 18.0],
        "Salad Sayur & Dada Ayam": [300.0, 4.0, 10.0, 25.0, 8.0],
        "Caesar Salad with Chicken": [400.0, 3.0, 5.0, 30.0, 25.0],
        "Club Sandwich": [550.0, 6.0, 4.0, 28.0, 22.0],
        "Beef Burrito": [700.0, 4.0, 8.0, 35.0, 30.0],
        "Chicken Tikka Masala + Naan": [800.0, 8.0, 6.0, 30.0, 40.0],
        "Fish and Chips": [850.0, 2.0, 4.0, 25.0, 50.0],
        "Pho Bo (Beef Soup)": [450.0, 4.0, 3.0, 25.0, 10.0],
        "Beef Lasagna": [650.0, 8.0, 4.0, 28.0, 35.0]
    }

def get_dinner_db():
    return {
        "Pilih Kustom / Kosong": [0.0, 0.0, 0.0, 0.0, 0.0],
        # Makanan Sehat (Diet / Berserat Tinggi)
        "Ikan Bakar (Tanpa Minyak) & Bayam": [250.0, 1.0, 5.0, 25.0, 8.0],
        "Tumis Dada Ayam Sayur": [280.0, 2.0, 6.0, 28.0, 10.0],
        "Sup Tomat Sayuran": [150.0, 4.0, 8.0, 5.0, 2.0],
        # Makanan Indonesia
        "Nasi Goreng Spesial": [650.0, 5.0, 2.0, 15.0, 25.0],
        "Sate Ayam + Lontong": [550.0, 8.0, 2.0, 30.0, 20.0],
        "Pecel Lele + Nasi": [600.0, 3.0, 2.0, 20.0, 30.0],
        "Martabak Telur (3 Potong)": [450.0, 2.0, 1.0, 12.0, 25.0],
        "Nasi Liwet": [500.0, 4.0, 2.0, 18.0, 22.0],
        "Pempek Kapal Selam": [350.0, 10.0, 1.0, 15.0, 18.0],
        "Bebek Goreng + Nasi": [900.0, 2.0, 1.0, 30.0, 65.0],
        "Sop Buntut + Nasi": [750.0, 4.0, 3.0, 35.0, 40.0],
        "Gudeg Jogja + Nasi": [650.0, 25.0, 6.0, 20.0, 22.0],
        "Tongseng Sapi + Nasi": [800.0, 12.0, 3.0, 30.0, 45.0],
        # Makanan Luar Negeri
        "Steak Daging & Kentang": [700.0, 2.0, 4.0, 45.0, 35.0],
        "Sushi Roll (8 Potong)": [400.0, 5.0, 2.0, 15.0, 5.0],
        "Sup Jamur Krim": [350.0, 4.0, 2.0, 8.0, 20.0],
        "Mac and Cheese": [550.0, 5.0, 2.0, 18.0, 25.0],
        "Grilled Salmon & Asparagus": [450.0, 1.0, 6.0, 40.0, 22.0],
        "Beef Stroganoff": [650.0, 5.0, 3.0, 30.0, 40.0],
        "Pad Thai": [550.0, 20.0, 4.0, 18.0, 15.0],
        "Chicken Kebab": [600.0, 6.0, 5.0, 35.0, 25.0],
        "Chicken Alfredo Pasta": [800.0, 5.0, 3.0, 30.0, 45.0],
        "Tonkotsu Ramen": [750.0, 5.0, 2.0, 25.0, 40.0],
        "Chicken Quesadilla": [550.0, 4.0, 3.0, 28.0, 25.0]
    }

def get_dataset():
    """
    Returns:
        X_adaline  : array (n,3) - fitur [kalori_norm, gula_norm, serat_norm]
        y_adaline  : array (n,1) - label bipolar {+1 Layak, -1 Hindari}
        X_backprop : array (n,5) - fitur [kalori, gula, serat, protein, lemak] (norm)
        y_backprop : array (n,3) - label one-hot {Sangat Sehat, Cukup Sehat, Tidak Sehat}
        food_names : list of str
    """

    daily_scenarios = [
        # --- Sangat Sehat (Kalori pas, Gula rendah, Serat & Protein tinggi) ---
        (1800, 25.0, 35.0, 85.0, 50.0,  1, 0),
        (2000, 30.0, 40.0, 95.0, 60.0,  1, 0),
        (1600, 20.0, 30.0, 75.0, 45.0,  1, 0),
        (2100, 35.0, 38.0, 100.0,65.0,  1, 0),
        (1900, 28.0, 32.0, 90.0, 55.0,  1, 0),
        (1750, 22.0, 34.0, 80.0, 48.0,  1, 0),
        (2050, 29.0, 39.0, 92.0, 58.0,  1, 0),
        (1850, 26.0, 36.0, 88.0, 52.0,  1, 0),

        # --- Cukup Sehat (Porsi wajar, tapi gizi kurang optimal / Kalori medium) ---
        (2200, 45.0, 25.0, 70.0, 65.0,  1, 1),
        (2300, 55.0, 20.0, 65.0, 70.0,  1, 1),
        (2100, 50.0, 22.0, 80.0, 60.0,  1, 1),
        (2400, 60.0, 18.0, 68.0, 75.0,  1, 1),
        (2150, 48.0, 24.0, 75.0, 68.0,  1, 1),
        (2250, 52.0, 21.0, 72.0, 72.0,  1, 1),
        (2350, 58.0, 19.0, 66.0, 78.0,  1, 1),
        (2450, 65.0, 16.0, 62.0, 82.0, -1, 1),

        # --- Tidak Sehat (Standar Junk Food: Kalori 2500+, Gula tinggi, Lemak Tinggi) ---
        (2600, 85.0, 12.0, 50.0, 95.0,  -1, 2),
        (2800, 95.0, 10.0, 45.0, 110.0, -1, 2),
        (3000, 110.0, 8.0, 55.0, 120.0, -1, 2),
        (2500, 80.0, 14.0, 40.0, 90.0,  -1, 2),
        (2700, 90.0, 11.0, 48.0, 105.0, -1, 2),
        (2900, 100.0, 9.0, 52.0, 115.0, -1, 2),
        (3100, 120.0, 7.0, 46.0, 125.0, -1, 2),
        (3200, 130.0, 6.0, 58.0, 135.0, -1, 2),
    ]

    food_names = [f"Skenario {i+1}" for i in range(len(daily_scenarios))]
    
    # Normalisasi Harian (Rekomendasi Rata-rata)
    scale = np.array([2500.0, 100.0, 40.0, 100.0, 100.0], dtype=float)
    raw = np.array([[r[0],r[1],r[2],r[3],r[4]] for r in daily_scenarios], dtype=float)
    X_norm = raw / scale

    X_adaline = X_norm[:, :3] # Kalori, Gula, Serat
    y_adaline = np.array([[r[5]] for r in daily_scenarios], dtype=float)
    
    X_backprop = X_norm
    y_bp_raw = np.array([r[6] for r in daily_scenarios])
    
    # One-hot encoding untuk 3 kelas
    y_backprop = np.zeros((len(y_bp_raw), 3))
    for i, label in enumerate(y_bp_raw):
        y_backprop[i, label] = 1.0

    return X_adaline, y_adaline, X_backprop, y_backprop, food_names

def normalize_input_adaline(kalori, gula, serat):
    return np.array([[kalori/2500.0, gula/100.0, serat/40.0]])

def normalize_input_backprop(kalori, gula, serat, protein, lemak):
    return np.array([[kalori/2500.0, gula/100.0, serat/40.0, protein/100.0, lemak/100.0]])
