import streamlit as st
import numpy as np
import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from models.adaline import Adaline
from models.backprop import BackpropANN
from data.food_dataset import (get_dataset, normalize_input_adaline,
                               normalize_input_backprop, get_breakfast_db,
                               get_lunch_db, get_dinner_db)
from utils.visualizer import (plot_mse_curve, plot_prediction_bar,
                               plot_weight_heatmap)

st.set_page_config(
    page_title="NutriSense",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Desain Minimalis & Clean
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .header-container { padding: 1.5rem 0 2rem 0; border-bottom: 1px solid rgba(128, 128, 128, 0.1); margin-bottom: 2rem; }
    .header-title { font-size: 2.4rem; font-weight: 700; color: var(--text-color); letter-spacing: -0.02em; margin-bottom: 0.2rem; }
    .header-subtitle { color: var(--text-color); opacity: 0.5; font-size: 1rem; font-weight: 400; }
    
    .metric-card { border: 1px solid rgba(128, 128, 128, 0.15); border-radius: 8px; padding: 16px; margin-bottom: 1rem; background: transparent; }
    .metric-card h4 { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-color); opacity: 0.5; margin-top: 0; margin-bottom: 8px; }
    .metric-card h3 { font-size: 1.4rem; font-weight: 600; margin: 0; color: var(--text-color); }
    
    .result-card { border-radius: 8px; padding: 20px; margin: 16px 0; border-left: 4px solid; background: var(--secondary-background-color); }
    .result-healthy { border-left-color: #10b981; }
    .result-healthy h3 { color: #10b981; margin: 0 0 4px 0; font-size: 1.2rem; }
    
    .result-moderate { border-left-color: #f59e0b; }
    .result-moderate h3 { color: #f59e0b; margin: 0 0 4px 0; font-size: 1.2rem; }
    
    .result-unhealthy { border-left-color: #ef4444; }
    .result-unhealthy h3 { color: #ef4444; margin: 0 0 4px 0; font-size: 1.2rem; }
    
    .result-card p { margin: 0; font-size: 0.95rem; color: var(--text-color); opacity: 0.8; }
    .footer { text-align: center; margin-top: 4rem; padding-top: 1rem; border-top: 1px solid rgba(128, 128, 128, 0.1); color: var(--text-color); opacity: 0.4; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def train_models():
    # Model will now train on Daily Scenarios (food_dataset.py)
    X_ad, y_ad, X_bp, y_bp, names = get_dataset()
    
    adaline_model = Adaline(learning_rate=0.005, epochs=2000, threshold=0.001)
    adaline_model.train(X_ad, y_ad)

    bp_model = BackpropANN(input_size=5, hidden_size=8, output_size=3,
                           learning_rate=0.1, epochs=15000)
    bp_model.train(X_bp, y_bp)

    return adaline_model, bp_model, (X_ad, y_ad, X_bp, y_bp, names)

with st.spinner("Memuat ulang model (Dataset Harian)..."):
    # Clear cache is not strictly required since code change in dependency might trigger it,
    # but to be safe we just call the cached function. Streamlit usually detects changes.
    adaline_model, bp_model, dataset = train_models()
X_ad, y_ad, X_bp, y_bp, food_names = dataset

CLASS_NAMES  = ["Sangat Sehat", "Cukup Sehat", "Tidak Sehat"]
CLASS_COLORS = ["result-healthy", "result-moderate", "result-unhealthy"]

# ================= SIDEBAR =================
st.sidebar.markdown("### NutriSense: Daily Plan")
st.sidebar.markdown("<span style='opacity:0.6; font-size:0.9rem;'>Pola Makan Harian Anda</span>", unsafe_allow_html=True)
st.sidebar.divider()

def render_meal_section(meal_name, key_prefix, db):
    food_options = list(db.keys())
    st.sidebar.markdown(f"**{meal_name}**")
    selected = st.sidebar.selectbox(f"Menu", food_options, key=f"{key_prefix}_sel")
    
    if selected == "Pilih Kustom / Kosong":
        col1, col2 = st.sidebar.columns(2)
        cal = col1.number_input("Kalori", 0.0, 2000.0, 0.0, step=10.0, key=f"{key_prefix}_cal")
        sugar = col2.number_input("Gula (g)", 0.0, 100.0, 0.0, step=1.0, key=f"{key_prefix}_sug")
        fiber = col1.number_input("Serat (g)", 0.0, 50.0, 0.0, step=1.0, key=f"{key_prefix}_fib")
        pro = col2.number_input("Protein (g)", 0.0, 100.0, 0.0, step=1.0, key=f"{key_prefix}_pro")
        fat = st.sidebar.number_input("Lemak (g)", 0.0, 100.0, 0.0, step=1.0, key=f"{key_prefix}_fat")
        return np.array([cal, sugar, fiber, pro, fat])
    else:
        macros = db[selected]
        st.sidebar.caption(f"Kcal: {macros[0]} | Gula: {macros[1]}g | Serat: {macros[2]}g | Pro: {macros[3]}g | Lemak: {macros[4]}g")
        return np.array(macros)

mac_breakfast = render_meal_section("🌅 Sarapan", "bf", get_breakfast_db())
st.sidebar.divider()
mac_lunch = render_meal_section("☀️ Makan Siang", "ln", get_lunch_db())
st.sidebar.divider()
mac_dinner = render_meal_section("🌙 Makan Malam", "dn", get_dinner_db())
st.sidebar.divider()

total_macros = mac_breakfast + mac_lunch + mac_dinner
kalori, gula, serat, protein, lemak = total_macros

st.sidebar.markdown("### Total Asupan Harian:")
st.sidebar.markdown(f"🔥 **Kalori:** {kalori:.1f} kcal")
st.sidebar.markdown(f"🍬 **Gula:** {gula:.1f} g")
st.sidebar.markdown(f"🥦 **Serat:** {serat:.1f} g")
st.sidebar.markdown(f"🥩 **Protein:** {protein:.1f} g")
st.sidebar.markdown(f"🥑 **Lemak:** {lemak:.1f} g")

analyze_btn = st.sidebar.button("Analisis Pola Makan", use_container_width=True, type="primary")

if analyze_btn:
    st.session_state["go_to_result"] = True

# ================= HEADER =================
st.markdown("""
<div class="header-container">
    <div class="header-title">NutriSense</div>
    <div class="header-subtitle">Daily Meal Plan Classifier</div>
</div>
""", unsafe_allow_html=True)

tab_home, tab_result, tab_analysis = st.tabs([
    "Beranda", "Hasil Analisis", "Metrik JST"
])

if st.session_state.get("go_to_result", False):
    import streamlit.components.v1 as components
    components.html("""
    <script>
        setTimeout(function() {
            const tabs = window.parent.document.querySelectorAll('[data-baseweb="tab"]');
            if (tabs && tabs.length > 1) { tabs[1].click(); }
        }, 150);
    </script>
    """, height=0)
    st.session_state["go_to_result"] = False

# ================= TAB 1: BERANDA =================
with tab_home:
    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        w_info = adaline_model.get_weights_info()
        st.markdown(f'<div class="metric-card"><h4>Model 1: Adaline</h4><h3>MSE: {w_info["final_mse"]:.5f}</h3></div>', unsafe_allow_html=True)
    with col_info2:
        arch = bp_model.get_architecture_info()
        st.markdown(f'<div class="metric-card"><h4>Model 2: Backprop</h4><h3>{arch["input_layer"]}→{arch["hidden_layer"]}→{arch["output_layer"]} Nodes</h3></div>', unsafe_allow_html=True)
    with col_info3:
        st.markdown(f'<div class="metric-card"><h4>Dataset Training</h4><h3>{len(food_names)} Skenario Harian</h3></div>', unsafe_allow_html=True)

    with st.expander("⚙️ Arsitektur Sistem Klasifikasi Harian"):
        st.markdown("""
        **1. Arsitektur Dua Lapis:**
        - **Filter Linear (Adaline):** Bertugas memisahkan data secara linier berdasarkan 3 fitur dasar (Total Kalori, Total Gula, Total Serat). Model ini menggunakan fungsi aktivasi *Signum* (bipolar) untuk memberikan keputusan awal "Layak" (+1) atau "Hindari" (-1).
        - **Klasifikasi Mendalam (Backpropagation):** Menerima 5 fitur lengkap harian dan memprosesnya melalui *Hidden Layer* dengan 8 node. Menggunakan fungsi aktivasi *Sigmoid*, model ini mengekstrak korelasi non-linear antara makronutrisi harian untuk menghasilkan probabilitas 3 kelas output.
        
        **2. Proses Pelatihan (Training):**
        Model tidak lagi dilatih dengan 1 jenis makanan, melainkan dilatih dengan **Skenario Pola Makan Harian**. Skala normalisasi disesuaikan dengan Angka Kecukupan Gizi (AKG) rata-rata: Kalori/2500, Gula/100g, Serat/40g, Protein/100g, Lemak/100g.
        """)

    st.divider()
    st.markdown("### Database Makanan (Per Porsi Rata-rata)")
    
    raw_data_display = []
    
    def add_to_display(db_dict, meal_type):
        for name, vals in db_dict.items():
            if name == "Pilih Kustom / Kosong": continue
            raw_data_display.append({
                "Waktu": meal_type,
                "Menu Makanan": name,
                "Kalori (kcal)": vals[0],
                "Gula (g)": vals[1],
                "Serat (g)": vals[2],
                "Protein (g)": vals[3],
                "Lemak (g)": vals[4]
            })
            
    add_to_display(get_breakfast_db(), "Sarapan")
    add_to_display(get_lunch_db(), "Makan Siang")
    add_to_display(get_dinner_db(), "Makan Malam")
        
    df = pd.DataFrame(raw_data_display)
    st.dataframe(df, use_container_width=True)

# ================= TAB 2: HASIL =================
with tab_result:
    if analyze_btn or sum(total_macros) > 0:
        st.markdown("### Laporan Analisis Pola Makan Harian Anda")
        
        # Prediksi Adaline
        x_ad = normalize_input_adaline(kalori, gula, serat)
        pred_ad = adaline_model.predict(x_ad)[0][0]
        net_ad = adaline_model.predict_raw(x_ad)[0][0]
        
        # Prediksi BP
        x_bp = normalize_input_backprop(kalori, gula, serat, protein, lemak)
        pred_bp = bp_model.predict(x_bp)[0]
        proba = bp_model.predict_proba(x_bp)
        
        w_ad_info = adaline_model.get_weights_info()
        w1, w2, w3 = w_ad_info['weights']
        b = w_ad_info['bias']

        # --- LANGKAH 1 ---
        st.markdown("#### Tahap 1: Evaluasi Linear Harian (Adaline)")
        st.markdown("<p style='font-size:0.95rem; opacity:0.8;'>Sistem mengevaluasi kelayakan dasar dari <b>total</b> asupan harian Anda.</p>", unsafe_allow_html=True)
        
        with st.expander("🧮 Tampilkan Jejak Perhitungan Adaline"):
            st.markdown(f"""
            **1. Normalisasi Input (Dibagi Target Harian RDA):**  
            - Kalori $\\div 2500$ = `{x_ad[0][0]:.4f}` ($x_1$)
            - Gula $\\div 100$ = `{x_ad[0][1]:.4f}` ($x_2$)
            - Serat $\\div 40$ = `{x_ad[0][2]:.4f}` ($x_3$)
            
            **2. Operasi Forward ($Net$):**  
            $Net = (x_1 \\cdot W_1) + (x_2 \\cdot W_2) + (x_3 \\cdot W_3) + Bias$  
            $Net = ({x_ad[0][0]:.4f} \\cdot {w1:.4f}) + ({x_ad[0][1]:.4f} \\cdot {w2:.4f}) + ({x_ad[0][2]:.4f} \\cdot {w3:.4f}) + ({b:.4f})$  
            $Net = {net_ad:.4f}$
            
            **3. Fungsi Aktivasi Bipolar:**  
            Karena `{net_ad:.4f}` {'≥ 0' if net_ad >= 0 else '< 0'}, maka output $y = {'+1' if pred_ad == 1 else '-1'}$.
            """)
            
        if pred_ad == 1:
            st.success("Keputusan Adaline: **`+1` (Lolos Filter).** *Rasio total kalori & gula harian Anda aman dibandingkan seratnya.*")
        else:
            st.error("Keputusan Adaline: **`-1` (Gagal Filter).** *Total gula/kalori harian Anda terdeteksi berlebih.*")

        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- LANGKAH 2 ---
        st.markdown("#### Tahap 2: Klasifikasi Multi-Kelas Harian (Backpropagation)")
        st.markdown("<p style='font-size:0.95rem; opacity:0.8;'>Sistem memproses seluruh 5 agregat makronutrisi untuk memetakan kategori kesehatan pola makan Anda secara komprehensif.</p>", unsafe_allow_html=True)
        
        with st.expander("🧠 Tampilkan Jejak Pemrosesan Backpropagation"):
            # Perhitungan Aktual untuk H1
            w1_h1 = bp_model.W1[:, 0]
            b1_h1 = bp_model.b1[0, 0]
            net_h1 = np.dot(x_bp[0], w1_h1) + b1_h1
            h1_val = 1.0 / (1.0 + np.exp(-np.clip(net_h1, -500, 500)))

            st.markdown(f"""
            **1. Normalisasi Input Harian ($X$):**  
            Kalori=`{x_bp[0][0]:.4f}`, Gula=`{x_bp[0][1]:.4f}`, Serat=`{x_bp[0][2]:.4f}`, Protein=`{x_bp[0][3]:.4f}`, Lemak=`{x_bp[0][4]:.4f}`
            
            **2. Operasi Forward (Hidden Layer) - *Contoh Node H1*:**  
            Matriks input ($1 \\times 5$) dikalikan dengan bobot $W_1$ kolom ke-1 dan ditambah bias.  
            $Net_{{H1}} = (X_1 \\cdot W1_{{1,1}}) + (X_2 \\cdot W1_{{2,1}}) + (X_3 \\cdot W1_{{3,1}}) + (X_4 \\cdot W1_{{4,1}}) + (X_5 \\cdot W1_{{5,1}}) + Bias$  
            $Net_{{H1}} = ({x_bp[0][0]:.4f} \\cdot {w1_h1[0]:.4f}) + ({x_bp[0][1]:.4f} \\cdot {w1_h1[1]:.4f}) + ({x_bp[0][2]:.4f} \\cdot {w1_h1[2]:.4f}) + ({x_bp[0][3]:.4f} \\cdot {w1_h1[3]:.4f}) + ({x_bp[0][4]:.4f} \\cdot {w1_h1[4]:.4f}) + ({b1_h1:.4f})$  
            $Net_{{H1}} = {net_h1:.4f}$  
            *Fungsi Sigmoid:* $H_1 = \\frac{{1}}{{1 + e^{{-({net_h1:.4f})}}}} = {h1_val:.4f}$
            
            **3. Klasifikasi Output:**  
            Sinyal dari ke-8 *Hidden Layer* dikalikan matriks bobot output $W_2$ ($8 \\times 3$) ditambah bias $b_2$, lalu dimasukkan lagi ke fungsi aktivasi Sigmoid untuk menjadi probabilitas akhir:
            - Node 1 (Sangat Sehat) = `{proba[0][0]:.4f}` (atau {proba[0][0]*100:.1f}%)
            - Node 2 (Cukup Sehat) = `{proba[0][1]:.4f}` (atau {proba[0][1]*100:.1f}%)
            - Node 3 (Tidak Sehat) = `{proba[0][2]:.4f}` (atau {proba[0][2]*100:.1f}%)
            """)
            
        st.markdown("- **Probabilitas Tingkat Kesehatan Harian:**")
        
        col_chart, col_metrics = st.columns([2, 3])
        with col_chart:
            st.pyplot(plot_prediction_bar(proba, CLASS_NAMES))
        with col_metrics:
            st.write(f"1. Sangat Sehat: `{proba[0][0]*100:.1f}%`")
            st.write(f"2. Cukup Sehat: `{proba[0][1]*100:.1f}%`")
            st.write(f"3. Tidak Sehat: `{proba[0][2]*100:.1f}%`")
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- KESIMPULAN ---
        st.markdown("#### Kesimpulan Akhir Pola Makan Harian")
        
        css_class = CLASS_COLORS[pred_bp]
        label = CLASS_NAMES[pred_bp]
        
        st.markdown(
            f'<div class="result-card {css_class}">'
            f'<h3>Kategori Pola Makan: {label}</h3>'
            f'<p>Berdasarkan analisis total asupan Anda (Sarapan, Siang, Malam), Jaringan Syaraf Tiruan memutuskan bahwa pola makan harian Anda termasuk kelas <b>{label}</b> dengan keyakinan sebesar {proba[0][pred_bp]*100:.1f}%.</p>'
            f'</div>', unsafe_allow_html=True
        )
        
        with st.expander("Tampilkan Rekapitulasi Nutrisi Harian"):
            col_n1, col_n2, col_n3, col_n4, col_n5 = st.columns(5)
            col_n1.metric("Kalori", f"{kalori} kcal")
            col_n2.metric("Gula", f"{gula} g")
            col_n3.metric("Serat", f"{serat} g")
            col_n4.metric("Protein", f"{protein} g")
            col_n5.metric("Lemak", f"{lemak} g")
            
    else:
        st.info("Pilih menu makanan untuk Sarapan, Siang, dan Malam di sidebar, lalu klik Analisis Pola Makan.")

# ================= TAB 3: METRIK =================
with tab_analysis:
    st.markdown("### Kurva Konvergensi JST Harian (MSE)")
    fig_mse = plot_mse_curve(adaline_model.history_mse, bp_model.history_mse)
    st.pyplot(fig_mse)
    
    st.divider()
    
    col_w_ad, col_w_bp = st.columns(2)
    
    with col_w_ad:
        st.markdown("### Bobot Adaline")
        w_ad_info = adaline_model.get_weights_info()
        ad_feats = ["Kalori (Total)", "Gula (Total)", "Serat (Total)"]
        for feat, w in zip(ad_feats, w_ad_info["weights"]):
            st.metric(feat, f"{w:.4f}")
        st.metric("Bias", f"{w_ad_info['bias']:.4f}")
        
    with col_w_bp:
        st.markdown("### Heatmap Backprop (W1)")
        st.pyplot(plot_weight_heatmap(bp_model.W1, "Input → Hidden"))

st.markdown("""
<div class="footer">
    NutriSense Daily Plan © 2026 | Moh Frendy Aprianto
</div>
""", unsafe_allow_html=True)
