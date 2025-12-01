import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings

# Atur matplotlib untuk menggunakan backend non-interaktif untuk menghindari masalah caching
plt.switch_backend('Agg')

# Tekan peringatan versi scikit-learn dan peringatan deprecation streamlit
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', message='.*use_container_width.*')
warnings.filterwarnings('ignore', message='.*Glyph.*missing from font.*')
st.set_page_config(
    page_title="Klasifikasi Transaksi Bank",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Kustom
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Muat model dan data referensi
@st.cache_resource
def load_model():
    """Muat model Random Forest yang telah dilatih"""
    try:
        model = joblib.load('explore_random_forest_classification.h5')
        return model
    except FileNotFoundError:
        st.error("File model tidak ditemukan: explore_random_forest_classification.h5")
        return None

@st.cache_data
def load_reference_data():
    """Muat data referensi untuk encoding"""
    try:
        data = pd.read_csv('data_clustering.csv')
        data_inverse = pd.read_csv('data_clustering_inverse.csv')
        return data, data_inverse
    except FileNotFoundError:
        st.error("File data tidak ditemukan")
        return None, None

# Pemetaan kategori dan deskripsi (berdasarkan Profil Cluster)
CATEGORY_MAP = {
    0: "🟣 Kategori A - Pensiunan (Konservatif & Stabil)",
    1: "🔵 Kategori B - Insinyur (Profesional & Stabil)",
    2: "🟢 Kategori C - Mahasiswa (Aktif Digital)",
    3: "🟡 Kategori D - Dokter (Premium Bernilai Tinggi)"
}

CATEGORY_DESCRIPTIONS = {
    0: "🟣 Pola Pensiunan - Transaksi konservatif dengan preferensi ATM. Saldo stabil dan sedang ($3.411 rata-rata). Pola rutin dan terkontrol. Risiko fraud Rendah-Sedang.",
    1: "🔵 Pola Insinyur - Transaksi profesional dengan preferensi cabang. Saldo besar dan stabil ($7.254 rata-rata). Pola terstruktur dan terencana. Risiko fraud Rendah, Nilai bisnis Tinggi.",
    2: "🟢 Pola Mahasiswa - Transaksi aktif digital melalui online. Saldo rendah ($2.612 rata-rata). Pola cepat dan berulang. RISIKO FRAUD TINGGI - perlu deteksi lanjut.",
    3: "🟡 Pola Dokter - Transaksi premium via ATM. Saldo sangat tinggi ($7.305 rata-rata). Pola stabil dan dapat diprediksi. Risiko fraud Sedang, Nilai bisnis Sangat Tinggi."
}

# Informasi & Insights Cluster
CLUSTER_PROFILES = {
    0: {
        "name": "🟣 Cluster 1: Pensiunan - ATM & Saldo Menengah",
        "professions": "Pensiunan",
        "channel": "ATM",
        "size": 488,
        "avg_age": 47.8,
        "avg_balance": 3411,
        "avg_transaction": 265,
        "duration": "~123d",
        "risk_level": "Rendah-Sedang",
        "business_value": "Menengah",
        "character": "Konservatif & Stabil",
        "characteristics": [
            "Bergantung pada ATM sebagai saluran transaksi utama",
            "Jumlah transaksi menengah",
            "Saldo stabil dan sedang",
            "Pola transaksi rutin dan terkontrol"
        ],
        "business_focus": [
            "Produk tabungan pensiun",
            "Layanan penarikan tunai stabil",
            "Asuransi kesehatan ringan",
            "Deposito jangka pendek"
        ],
        "security_measures": [
            "Keamanan ATM yang ditingkatkan",
            "Verifikasi SMS untuk transaksi besar",
            "Batas penarikan harian",
            "Autentikasi biometrik"
        ]
    },
    1: {
        "name": "🔵 Cluster 2: Insinyur - Cabang & Saldo Tinggi",
        "professions": "Insinyur",
        "channel": "Cabang",
        "size": 751,
        "avg_age": 45.5,
        "avg_balance": 7254,
        "avg_transaction": 250,
        "risk_level": "Rendah",
        "business_value": "Tinggi",
        "character": "Profesional & Stabil",
        "characteristics": [
            "Lebih suka transaksi offline di kantor cabang",
            "Saldo besar dan stabil",
            "Pola transaksi terstruktur dan terencana",
            "Preferensi untuk interaksi personal dengan bank"
        ],
        "business_focus": [
            "Produk investasi",
            "Kredit kepemilikan properti",
            "Manajemen kekayaan",
            "Asuransi jiwa"
        ],
        "security_measures": [
            "Verifikasi tatap muka untuk perubahan akun",
            "Autentikasi dua faktor",
            "Monitoring pola transfer yang tidak biasa",
            "Verifikasi latar belakang"
        ]
    },
    2: {
        "name": "🟢 Cluster 3: Mahasiswa - Online & Saldo Rendah",
        "professions": "Mahasiswa",
        "channel": "Online",
        "size": 627,
        "avg_age": 39.3,
        "avg_balance": 2612,
        "avg_transaction": 259,
        "risk_level": "TINGGI ⚠️",
        "business_value": "Menengah (Potensi Masa Depan)",
        "character": "Aktif Digital",
        "characteristics": [
            "Ketergantungan berat pada transaksi online",
            "Saldo rendah dengan mobilitas transaksi tinggi",
            "Pola transaksi cepat dan berulang",
            "Potensi anomali tinggi (login, IP, perangkat)"
        ],
        "business_focus": [
            "Produk e-wallet dan pembayaran digital",
            "Kartu debit digital",
            "Pinjaman mikro",
            "Program cashback",
            "Fitur budgeting"
        ],
        "security_measures": [
            "Sistem deteksi fraud berbasis ML real-time",
            "Autentikasi multi-faktor wajib",
            "Device fingerprinting",
            "Analitik perilaku",
            "Opsi whitelist IP",
            "Pemeriksaan kecepatan transaksi",
            "Sistem alert langsung"
        ]
    },
    3: {
        "name": "🟡 Cluster 4: Dokter - ATM & Saldo Sangat Tinggi",
        "professions": "Dokter",
        "channel": "ATM",
        "size": 367,
        "avg_age": 47.3,
        "avg_balance": 7305,
        "avg_transaction": 249,
        "risk_level": "Sedang",
        "business_value": "Sangat Tinggi",
        "character": "Premium Bernilai Tinggi",
        "characteristics": [
            "Mengutamakan kecepatan transaksi melalui ATM",
            "Saldo tinggi secara konsisten",
            "Pola transaksi stabil dan dapat diprediksi",
            "Segmen profesional berpenghasilan tinggi"
        ],
        "business_focus": [
            "Asuransi premium (kesehatan, jiwa, properti)",
            "Pinjaman praktik medis",
            "Investasi berisiko rendah-menengah",
            "Produk pendapatan tetap",
            "Investasi real estat"
        ],
        "security_measures": [
            "Manajemen white-list untuk akun bernilai tinggi",
            "Deteksi anomali untuk saldo besar",
            "Notifikasi langsung untuk transaksi mencurigakan",
            "Tim investigasi fraud dedicated",
            "Biometrik + PIN untuk transaksi besar"
        ]
    }
}

def get_category_label(class_num):
    """Dapatkan label kategori"""
    return CATEGORY_MAP.get(int(class_num), f"Kategori Tidak Dikenal {class_num}")

def get_category_description(class_num):
    """Dapatkan deskripsi kategori"""
    return CATEGORY_DESCRIPTIONS.get(int(class_num), "Deskripsi tidak tersedia")

# Inisialisasi model
model = load_model()
reference_data, data_inverse = load_reference_data()

# Fungsi helper untuk menampilkan plot dengan aman
def safe_pyplot(fig):
    """Tampilkan plot dan bersihkan cache matplotlib"""
    st.pyplot(fig)
    plt.close(fig)

@st.cache_resource
def create_label_encoders(data_inverse):
    """Buat dan sesuaikan label encoders"""
    from sklearn.preprocessing import LabelEncoder
    le_type = LabelEncoder()
    le_channel = LabelEncoder()
    le_occupation = LabelEncoder()
    
    le_type.fit(data_inverse['TransactionType'].unique())
    le_channel.fit(data_inverse['Channel'].unique())
    le_occupation.fit(data_inverse['CustomerOccupation'].unique())
    
    return le_type, le_channel, le_occupation

def normalize_input(amount, age, duration, balance, data_inverse):
    """Normalisasi nilai input berdasarkan data pelatihan"""
    amount_min = data_inverse['TransactionAmount'].min()
    amount_max = data_inverse['TransactionAmount'].max()
    age_min = data_inverse['CustomerAge'].min()
    age_max = data_inverse['CustomerAge'].max()
    duration_min = data_inverse['TransactionDuration'].min()
    duration_max = data_inverse['TransactionDuration'].max()
    balance_min = data_inverse['AccountBalance'].min()
    balance_max = data_inverse['AccountBalance'].max()
    
    norm_amount = np.clip((amount - amount_min) / (amount_max - amount_min), 0, 1)
    norm_age = np.clip((age - age_min) / (age_max - age_min), 0, 1)
    norm_duration = np.clip((duration - duration_min) / (duration_max - duration_min), 0, 1)
    norm_balance = np.clip((balance - balance_min) / (balance_max - balance_min), 0, 1)
    
    return norm_amount, norm_age, norm_duration, norm_balance, {
        'amount': (amount_min, amount_max),
        'age': (age_min, age_max),
        'duration': (duration_min, duration_max),
        'balance': (balance_min, balance_max)
    }

def validate_input(amount, age, duration, balance, data_inverse):
    """Validasi nilai input dan kembalikan peringatan"""
    warnings_list = []
    amount_min, amount_max = data_inverse['TransactionAmount'].min(), data_inverse['TransactionAmount'].max()
    age_min, age_max = data_inverse['CustomerAge'].min(), data_inverse['CustomerAge'].max()
    duration_min, duration_max = data_inverse['TransactionDuration'].min(), data_inverse['TransactionDuration'].max()
    balance_min, balance_max = data_inverse['AccountBalance'].min(), data_inverse['AccountBalance'].max()
    
    if amount < amount_min or amount > amount_max:
        warnings_list.append(f"⚠️ Jumlah ${amount:,.0f} berada di luar kisaran pelatihan (${amount_min:,.0f} - ${amount_max:,.0f})")
    if age < age_min or age > age_max:
        warnings_list.append(f"⚠️ Usia {age} berada di luar kisaran pelatihan ({age_min:.0f} - {age_max:.0f})")
    if duration < duration_min or duration > duration_max:
        warnings_list.append(f"⚠️ Durasi {duration}d berada di luar kisaran pelatihan ({duration_min:.0f} - {duration_max:.0f}d)")
    if balance < balance_min or balance > balance_max:
        warnings_list.append(f"⚠️ Saldo ${balance:,.0f} berada di luar kisaran pelatihan (${balance_min:,.0f} - ${balance_max:,.0f})")
    
    return warnings_list

# Inisialisasi session state untuk navigasi halaman
if 'current_page' not in st.session_state:
    st.session_state.current_page = "🏠 Beranda"

# Navigasi Bilah Sisi
st.sidebar.title("🏦 Klasifikasi Transaksi Bank")
st.sidebar.markdown("---")

# Custom CSS untuk tombol bilah sisi
st.sidebar.markdown("""
    <style>
    .sidebar-button {
        width: 100%;
        padding: 12px 16px;
        margin-bottom: 8px;
        border: 2px solid #e0e0e0;
        border-radius: 8px;
        background-color: #f8f9fa;
        cursor: pointer;
        font-size: 14px;
        font-weight: 500;
        text-align: left;
        transition: all 0.3s ease;
    }
    .sidebar-button:hover {
        background-color: #e8eef7;
        border-color: #3498db;
    }
    .sidebar-button.active {
        background-color: #3498db;
        color: white;
        border-color: #3498db;
    }
    </style>
""", unsafe_allow_html=True)

# Tombol navigasi
nav_items = [
    ("🏠 Beranda", "home"),
    ("📊 Prediksi Tunggal", "single"),
    ("📈 Prediksi Batch", "batch"),
    ("📉 Analisis Data", "analysis"),
    ("🎯 Kinerja Model", "performance"),
    ("🔬 Analisis Cluster", "cluster"),
    ("📋 Riwayat Prediksi", "history")
]

st.sidebar.markdown("**Menu Navigasi**")

for label, key in nav_items:
    is_active = st.session_state.current_page == label
    button_style = "active" if is_active else ""
    
    if st.sidebar.button(
        label,
        key=f"nav_{key}",
        use_container_width=True,
        type="primary" if is_active else "secondary"
    ):
        st.session_state.current_page = label
        st.rerun()

st.sidebar.markdown("---")

# Bagian pengaturan
st.sidebar.subheader("⚙️ Pengaturan")
theme_option = st.sidebar.select_slider(
    "Kecerahan Tema",
    options=["Gelap", "Normal", "Terang"],
    value="Normal"
)

st.sidebar.markdown("---")
st.sidebar.info("""
    **Tips Cepat:**
    - Gunakan Prediksi Tunggal untuk transaksi individu
    - Prediksi Batch untuk banyak catatan
    - Periksa Analisis Cluster untuk wawasan pelanggan
""")

page = st.session_state.current_page

# Konten utama
if page == "🏠 Beranda":
    st.title("🏦 Sistem Klasifikasi Transaksi Bank")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Tipe Model", "Random Forest")
    with col2:
        st.metric("Fitur", "7")
    with col3:
        st.metric("Status", "Aktif ✓")
    
    st.markdown("---")
    
    st.subheader("📋 Ringkasan Sistem")
    st.info("""
    Sistem ini mengklasifikasikan transaksi bank berdasarkan berbagai fitur:
    
    **Fitur Masukan:**
    - 💰 Jumlah Transaksi: Nilai uang dari transaksi
    - 🔄 Tipe Transaksi: Jenis transaksi (misalnya, Transfer, Setoran, Penarikan)
    - 📱 Saluran: Metode yang digunakan (misalnya, Seluler, ATM, Daring)
    - 👤 Usia Pelanggan: Usia pelanggan
    - 💼 Pekerjaan Pelanggan: Bidang profesional pelanggan
    - ⏱️ Durasi Transaksi: Waktu yang diperlukan untuk menyelesaikan transaksi
    - 🏧 Saldo Akun: Saldo saat ini di akun
    
    **Keluaran:**
    Klasifikasi ke dalam kategori transaksi yang berbeda berdasarkan model yang dilatih.
    """)
    
    st.markdown("---")
    st.subheader("🚀 Cara Menggunakan")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Prediksi Tunggal
        - Masukkan detail transaksi secara manual
        - Dapatkan hasil klasifikasi instan
        - Lihat kepercayaan prediksi
        """)
    
    with col2:
        st.markdown("""
        ### Prediksi Batch
        - Unggah file CSV dengan banyak transaksi
        - Proses semua catatan sekaligus
        - Unduh hasil sebagai CSV
        """)

elif page == "📊 Prediksi Tunggal":
    st.title("📊 Prediksi Transaksi Tunggal")
    st.markdown("---")
    
    if model is None or data_inverse is None:
        st.error("Model atau data tidak dapat dimuat. Silakan periksa file.")
    else:
        # Tampilkan kisaran input dari data pelatihan
        with st.expander("ℹ️ Kisaran Masukan yang Diharapkan (dari Data Pelatihan)"):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Jumlah:** $ {data_inverse['TransactionAmount'].min():,.0f} - $ {data_inverse['TransactionAmount'].max():,.0f}")
                st.write(f"**Usia:** {data_inverse['CustomerAge'].min():.0f} - {data_inverse['CustomerAge'].max():.0f} tahun")
            with col2:
                st.write(f"**Durasi:** {data_inverse['TransactionDuration'].min():.0f} - {data_inverse['TransactionDuration'].max():.0f}d")
                st.write(f"**Saldo:** $ {data_inverse['AccountBalance'].min():,.0f} - $ {data_inverse['AccountBalance'].max():,.0f}")
        
        st.markdown("---")
        
        # Buat dua kolom untuk masukan
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Detail Transaksi")
            
            transaction_amount = st.number_input(
                "💰 Jumlah Transaksi ($)",
                min_value=0.0,
                max_value=float(data_inverse['TransactionAmount'].max()) * 2,
                value=float(data_inverse['TransactionAmount'].median()),
                step=100.0
            )
            
            transaction_type = st.selectbox(
                "🔄 Tipe Transaksi",
                sorted(data_inverse['TransactionType'].unique())
            )
            
            channel = st.selectbox(
                "📱 Saluran",
                sorted(data_inverse['Channel'].unique())
            )
            
            customer_age = st.number_input(
                "👤 Usia Pelanggan",
                min_value=10,
                max_value=120,
                value=int(data_inverse['CustomerAge'].median()),
                step=1
            )
        
        with col2:
            st.subheader("Informasi Tambahan")
            
            occupation = st.selectbox(
                "💼 Pekerjaan Pelanggan",
                sorted(data_inverse['CustomerOccupation'].unique())
            )
            
            transaction_duration = st.number_input(
                "⏱️ Durasi Transaksi (detik)",
                min_value=0.0,
                max_value=float(data_inverse['TransactionDuration'].max()) * 2,
                value=float(data_inverse['TransactionDuration'].median()),
                step=10.0
            )
            
            account_balance = st.number_input(
                "🏧 Saldo Akun ($)",
                min_value=0.0,
                max_value=float(data_inverse['AccountBalance'].max()) * 2,
                value=float(data_inverse['AccountBalance'].median()),
                step=1000.0
            )
        
        st.markdown("---")
        
        # Tombol prediksi
        if st.button("🔍 Klasifikasi Transaksi", use_container_width=True):
            # Validasi masukan
            warnings_list = validate_input(transaction_amount, customer_age, transaction_duration, account_balance, data_inverse)
            
            if warnings_list:
                for warning in warnings_list:
                    st.warning(warning)
            
            # Normalisasi masukan
            norm_amount, norm_age, norm_duration, norm_balance, ranges = normalize_input(
                transaction_amount, customer_age, transaction_duration, account_balance, data_inverse
            )
            
            # Dapatkan label encoders
            le_type, le_channel, le_occupation = create_label_encoders(data_inverse)
            
            try:
                # Encode variabel kategorikal
                encoded_type = le_type.transform([transaction_type])[0]
                encoded_channel = le_channel.transform([channel])[0]
                encoded_occupation = le_occupation.transform([occupation])[0]
                
                # Persiapkan data masukan
                input_data_encoded = pd.DataFrame({
                    'TransactionAmount': [norm_amount],
                    'TransactionType': [encoded_type],
                    'Channel': [encoded_channel],
                    'CustomerAge': [norm_age],
                    'CustomerOccupation': [encoded_occupation],
                    'TransactionDuration': [norm_duration],
                    'AccountBalance': [norm_balance]
                })
                
                # Urutkan kembali kolom untuk mencocokkan data pelatihan
                input_data_encoded = input_data_encoded[reference_data.drop('Target', axis=1).columns]
                
                # Buat prediksi
                prediction = model.predict(input_data_encoded)[0]
                probabilities = model.predict_proba(input_data_encoded)[0]
                
                # Dapatkan label kategori dan deskripsi
                category_label = get_category_label(prediction)
                category_desc = get_category_description(prediction)
                confidence = np.max(probabilities) * 100
                
                # Tambahkan ke riwayat
                if 'prediction_history' not in st.session_state:
                    st.session_state.prediction_history = []
                
                st.session_state.prediction_history.append({
                    'Waktu': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'Jumlah': transaction_amount,
                    'Tipe': transaction_type,
                    'Saluran': channel,
                    'Usia': customer_age,
                    'Pekerjaan': occupation,
                    'Kategori_Diprediksi': category_label,
                    'Kepercayaan': confidence / 100
                })
                
                # Tampilkan hasil
                st.markdown("---")
                st.subheader("📈 Hasil Klasifikasi")
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.success(f"### {category_label}")
                    st.info(category_desc)
                
                with col2:
                    st.metric("Kepercayaan", f"{confidence:.2f}%")
                
                st.markdown("---")
                st.subheader("📊 Probabilitas Kelas")
                
                # Buat dataframe probabilitas dengan label
                classes = model.classes_
                class_labels = [get_category_label(c) for c in classes]
                prob_df = pd.DataFrame({
                    'Kelas': classes,
                    'Kategori': class_labels,
                    'Probabilitas': probabilities
                }).sort_values('Probabilitas', ascending=False)
                
                # Tampilkan sebagai bagan batang
                fig, ax = plt.subplots(figsize=(12, 5))
                colors = ['#2ecc71' if p == np.max(probabilities) else '#3498db' 
                         for p in prob_df['Probabilitas']]
                bars = ax.barh(prob_df['Kategori'], prob_df['Probabilitas'], color=colors)
                ax.set_xlabel('Probabilitas', fontsize=12)
                ax.set_title('Probabilitas Klasifikasi per Kategori', fontsize=14, fontweight='bold')
                ax.set_xlim(0, 1)
                
                # Tambahkan label nilai
                for i, (idx, row) in enumerate(prob_df.iterrows()):
                    ax.text(row['Probabilitas'] + 0.02, i, f"{row['Probabilitas']:.2%}", 
                           va='center', fontsize=10)
                
                plt.tight_layout()
                safe_pyplot(fig)
                
                st.markdown("---")
                st.subheader("📋 Ringkasan Masukan")
                
                summary_col1, summary_col2 = st.columns(2)
                
                with summary_col1:
                    st.write(f"**Jumlah Transaksi:** $ {transaction_amount:,.0f}")
                    st.write(f"**Tipe Transaksi:** {transaction_type}")
                    st.write(f"**Saluran:** {channel}")
                    st.write(f"**Usia Pelanggan:** {customer_age} tahun")
                
                with summary_col2:
                    st.write(f"**Pekerjaan:** {occupation}")
                    st.write(f"**Durasi:** {transaction_duration:.0f} detik")
                    st.write(f"**Saldo Akun:** $ {account_balance:,.0f}")
                
                st.success("✅ Prediksi ditambahkan ke riwayat!")
                
            except Exception as e:
                st.error(f"Kesalahan selama prediksi: {str(e)}")

elif page == "📈 Prediksi Batch":
    st.title("📈 Prediksi Transaksi Batch")
    st.markdown("---")
    
    if model is None or data_inverse is None:
        st.error("Model atau data tidak dapat dimuat. Silakan periksa file.")
    else:
        st.info("Unggah file CSV dengan kolom berikut: TransactionAmount, TransactionType, Channel, CustomerAge, CustomerOccupation, TransactionDuration, AccountBalance")
        
        uploaded_file = st.file_uploader("Pilih file CSV", type="csv")
        
        if uploaded_file is not None:
            try:
                # Baca file yang diunggah
                df = pd.read_csv(uploaded_file)
                
                st.subheader("📋 Pratinjau Data")
                st.dataframe(df.head(10), width='stretch')
                
                st.write(f"Total catatan: **{len(df)}**")
                
                # Buat prediksi
                if st.button("🔍 Klasifikasi Semua Transaksi", use_container_width=True):
                    with st.spinner("Memproses transaksi..."):
                        # Dapatkan label encoders
                        le_type, le_channel, le_occupation = create_label_encoders(data_inverse)
                        
                        # Persiapkan data untuk encoding
                        df_encoded = df.copy()
                        
                        # Normalisasi fitur numerik
                        amount_min, amount_max = data_inverse['TransactionAmount'].min(), data_inverse['TransactionAmount'].max()
                        age_min, age_max = data_inverse['CustomerAge'].min(), data_inverse['CustomerAge'].max()
                        duration_min, duration_max = data_inverse['TransactionDuration'].min(), data_inverse['TransactionDuration'].max()
                        balance_min, balance_max = data_inverse['AccountBalance'].min(), data_inverse['AccountBalance'].max()
                        
                        df_encoded['TransactionAmount'] = np.clip((df['TransactionAmount'] - amount_min) / (amount_max - amount_min), 0, 1)
                        df_encoded['CustomerAge'] = np.clip((df['CustomerAge'] - age_min) / (age_max - age_min), 0, 1)
                        df_encoded['TransactionDuration'] = np.clip((df['TransactionDuration'] - duration_min) / (duration_max - duration_min), 0, 1)
                        df_encoded['AccountBalance'] = np.clip((df['AccountBalance'] - balance_min) / (balance_max - balance_min), 0, 1)
                        
                        # Transform variabel kategorikal
                        try:
                            df_encoded['TransactionType'] = le_type.transform(df['TransactionType'])
                            df_encoded['Channel'] = le_channel.transform(df['Channel'])
                            df_encoded['CustomerOccupation'] = le_occupation.transform(df['CustomerOccupation'])
                        except ValueError as e:
                            st.error(f"Kesalahan encoding: {str(e)}")
                            st.stop()
                        
                        # Urutkan kembali kolom
                        df_encoded = df_encoded[reference_data.drop('Target', axis=1).columns]
                        
                        # Buat prediksi
                        predictions = model.predict(df_encoded)
                        probabilities = model.predict_proba(df_encoded)
                        
                        # Tambahkan prediksi ke dataframe asli dengan label kategori
                        result_df = df.copy()
                        result_df['Kategori_Diprediksi'] = [get_category_label(p) for p in predictions]
                        result_df['Kepercayaan'] = np.max(probabilities, axis=1)
                        
                        st.markdown("---")
                        st.subheader("✅ Hasil Prediksi")
                        
                        # Tambahkan opsi penyaringan
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            confidence_filter = st.slider("Saring berdasarkan kepercayaan minimum:", 0.0, 1.0, 0.0, 0.05)
                        with col2:
                            selected_categories = st.multiselect("Saring berdasarkan kategori:", 
                                                                  result_df['Kategori_Diprediksi'].unique(),
                                                                  default=result_df['Kategori_Diprediksi'].unique())
                        with col3:
                            st.write("")
                        
                        # Terapkan penyaringan
                        filtered_df = result_df[
                            (result_df['Kepercayaan'] >= confidence_filter) & 
                            (result_df['Kategori_Diprediksi'].isin(selected_categories))
                        ]
                        
                        st.dataframe(filtered_df, width='stretch')
                        st.write(f"Menampilkan **{len(filtered_df)}** dari **{len(result_df)}** catatan")
                        
                        # Statistik
                        st.markdown("---")
                        st.subheader("📊 Statistik Prediksi")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Prediksi", len(result_df))
                        
                        with col2:
                            avg_confidence = result_df['Kepercayaan'].mean() * 100
                            st.metric("Kepercayaan Rata-rata", f"{avg_confidence:.2f}%")
                        
                        with col3:
                            st.metric("Kategori Unik", result_df['Kategori_Diprediksi'].nunique())
                        
                        with col4:
                            high_confidence = (result_df['Kepercayaan'] >= 0.8).sum()
                            st.metric("Kepercayaan Tinggi (≥80%)", high_confidence)
                        
                        st.markdown("---")
                        st.subheader("📈 Distribusi Kategori")
                        
                        # Distribusi kelas
                        class_dist = result_df['Kategori_Diprediksi'].value_counts()
                        
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            fig, ax = plt.subplots(figsize=(12, 5))
                            class_dist.plot(kind='bar', ax=ax, color='#3498db')
                            ax.set_title('Distribusi Kategori yang Diprediksi', fontsize=14, fontweight='bold')
                            ax.set_xlabel('Kategori', fontsize=12)
                            ax.set_ylabel('Jumlah', fontsize=12)
                            plt.xticks(rotation=45, ha='right')
                            plt.tight_layout()
                            safe_pyplot(fig)
                        
                        with col2:
                            st.write("**Jumlah Kategori:**")
                            for cat, count in class_dist.items():
                                percentage = (count / len(result_df)) * 100
                                st.write(f"{cat}: {count} ({percentage:.1f}%)")
                        
                        # Unduh hasil
                        st.markdown("---")
                        st.subheader("💾 Unduh Hasil")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            csv = result_df.to_csv(index=False)
                            st.download_button(
                                label="📥 CSV",
                                data=csv,
                                file_name=f"prediksi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv"
                            )
                        
                        with col2:
                            json_data = result_df.to_json(orient='records', indent=2)
                            st.download_button(
                                label="📥 JSON",
                                data=json_data,
                                file_name=f"prediksi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                mime="application/json"
                            )
                        
                        with col3:
                            try:
                                excel_buffer = pd.ExcelWriter('/tmp/prediksi.xlsx', engine='openpyxl')
                                result_df.to_excel(excel_buffer, index=False, sheet_name='Prediksi')
                                excel_buffer.close()
                                with open('/tmp/prediksi.xlsx', 'rb') as f:
                                    excel_data = f.read()
                                st.download_button(
                                    label="📥 Excel",
                                    data=excel_data,
                                    file_name=f"prediksi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                                )
                            except:
                                st.warning("Ekspor Excel memerlukan openpyxl. Instal dengan: pip install openpyxl")
                        
            except Exception as e:
                st.error(f"Kesalahan memproses file: {str(e)}")

elif page == "📉 Analisis Data":
    st.title("📉 Analisis Data & Informasi Model")
    st.markdown("---")
    
    if reference_data is None:
        st.error("Data referensi tidak dapat dimuat.")
    else:
        tab1, tab2, tab3 = st.tabs(["📊 Ringkasan Dataset", "📈 Distribusi Fitur", "🔍 Info Model"])
        
        with tab1:
            st.subheader("Statistik Dataset")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Catatan", len(reference_data))
            
            with col2:
                st.metric("Total Fitur", len(reference_data.columns) - 1)
            
            with col3:
                st.metric("Kelas", reference_data['Target'].nunique())
            
            st.markdown("---")
            st.subheader("Ringkasan Data")
            
            # Tampilkan statistik
            st.write("**Fitur Numerik:**")
            st.dataframe(reference_data.describe(), width='stretch')
            
            st.markdown("---")
            st.write("**Fitur Kategorikal:**")
            
            cat_cols = ['TransactionType', 'Channel', 'CustomerOccupation']
            
            for col in cat_cols:
                st.write(f"**{col}:** {reference_data[col].nunique()} nilai unik")
                value_counts = reference_data[col].value_counts()
                st.dataframe(value_counts, width='stretch')
                st.markdown("---")
        
        with tab2:
            st.subheader("Distribusi Fitur")
            
            # Fitur numerik
            num_cols = ['TransactionAmount', 'CustomerAge', 'TransactionDuration', 'AccountBalance']
            
            col1, col2 = st.columns(2)
            
            for i, col in enumerate(num_cols):
                if i % 2 == 0:
                    with col1:
                        fig, ax = plt.subplots(figsize=(8, 5))
                        reference_data[col].hist(bins=30, ax=ax, color='#3498db', edgecolor='black')
                        ax.set_title(f'Distribusi {col}', fontsize=12, fontweight='bold')
                        ax.set_xlabel(col, fontsize=10)
                        ax.set_ylabel('Frekuensi', fontsize=10)
                        plt.tight_layout()
                        safe_pyplot(fig)
                else:
                    with col2:
                        fig, ax = plt.subplots(figsize=(8, 5))
                        reference_data[col].hist(bins=30, ax=ax, color='#2ecc71', edgecolor='black')
                        ax.set_title(f'Distribusi {col}', fontsize=12, fontweight='bold')
                        ax.set_xlabel(col, fontsize=10)
                        ax.set_ylabel('Frekuensi', fontsize=10)
                        plt.tight_layout()
                        safe_pyplot(fig)
            
            # Fitur kategorikal
            st.markdown("---")
            st.subheader("Distribusi Fitur Kategorikal")
            
            cat_cols = ['TransactionType', 'Channel', 'CustomerOccupation']
            
            for cat_col in cat_cols:
                fig, ax = plt.subplots(figsize=(10, 5))
                reference_data[cat_col].value_counts().plot(kind='bar', ax=ax, color='#9b59b6')
                ax.set_title(f'Distribusi {cat_col}', fontsize=12, fontweight='bold')
                ax.set_xlabel(cat_col, fontsize=10)
                ax.set_ylabel('Jumlah', fontsize=10)
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                safe_pyplot(fig)
        
        with tab3:
            st.subheader("Informasi Model")
            
            if model is not None:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("""
                    **Tipe Model:** Klasifikasi Random Forest
                    
                    **Fitur:** 7
                    
                    **Sumber Data:** data_clustering.csv
                    """)
                
                with col2:
                    if hasattr(model, 'n_estimators'):
                        st.write(f"**Jumlah Pohon:** {model.n_estimators}")
                    
                    if hasattr(model, 'max_depth'):
                        st.write(f"**Kedalaman Maksimal:** {model.max_depth}")
                    
                    if hasattr(model, 'n_features_in_'):
                        st.write(f"**Fitur Masukan:** {model.n_features_in_}")
                
                st.markdown("---")
                st.subheader("Pentingnya Fitur")
                
                if hasattr(model, 'feature_importances_'):
                    features = reference_data.drop('Target', axis=1).columns
                    importances = model.feature_importances_
                    
                    # Buat dataframe pentingnya fitur
                    feature_imp_df = pd.DataFrame({
                        'Fitur': features,
                        'Pentingnya': importances
                    }).sort_values('Pentingnya', ascending=False)
                    
                    # Plot pentingnya fitur
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.barh(feature_imp_df['Fitur'], feature_imp_df['Pentingnya'], color='#e74c3c')
                    ax.set_xlabel('Skor Pentingnya', fontsize=12)
                    ax.set_title('Pentingnya Fitur dalam Model Random Forest', fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    safe_pyplot(fig)
                    
                    st.dataframe(feature_imp_df, width='stretch')

elif page == "🎯 Kinerja Model":
    st.title("🎯 Metrik Kinerja Model")
    st.markdown("---")
    
    if model is None or reference_data is None:
        st.error("Model atau data tidak dapat dimuat.")
    else:
        from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report, accuracy_score, precision_score, recall_score, f1_score
        from sklearn.preprocessing import label_binarize
        
        st.info("Metrik kinerja model dievaluasi pada data pelatihan. Catatan: Untuk produksi, ini harus dievaluasi pada set uji terpisah.")
        
        # Hitung prediksi pada dataset lengkap
        X = reference_data.drop('Target', axis=1)
        y_true = reference_data['Target']
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)
        
        # Metrik Keseluruhan
        st.subheader("📊 Metrik Kinerja Keseluruhan")
        
        accuracy = accuracy_score(y_true, y_pred)
        macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Akurasi", f"{accuracy:.4f}")
        with col2:
            st.metric("Presisi Rata-rata", f"{macro_precision:.4f}")
        with col3:
            st.metric("Recall Rata-rata", f"{macro_recall:.4f}")
        with col4:
            st.metric("F1-Score Rata-rata", f"{macro_f1:.4f}")
        
        st.markdown("---")
        
        # Matriks Kebingungan
        st.subheader("🔲 Matriks Kebingungan")
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap='Blues', aspect='auto')
        
        # Atur tanda centang dan label
        classes = model.classes_
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([f'Kelas {c}' for c in classes])
        ax.set_yticklabels([f'Kelas {c}' for c in classes])
        
        # Tambahkan anotasi teks
        for i in range(len(classes)):
            for j in range(len(classes)):
                text = ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        
        ax.set_ylabel('Label Benar', fontsize=12)
        ax.set_xlabel('Label Diprediksi', fontsize=12)
        ax.set_title('Matriks Kebingungan', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        safe_pyplot(fig)
        
        st.markdown("---")
        
        # Metrik Per-Kelas
        st.subheader("📈 Metrik Per-Kelas")
        
        class_metrics = []
        for cls in model.classes_:
            mask = (y_true == cls)
            class_acc = accuracy_score(y_true[mask], y_pred[mask]) if mask.sum() > 0 else 0
            class_prec = precision_score(y_true, y_pred, labels=[cls], average='macro', zero_division=0)
            class_rec = recall_score(y_true, y_pred, labels=[cls], average='macro', zero_division=0)
            class_f1 = f1_score(y_true, y_pred, labels=[cls], average='macro', zero_division=0)
            
            class_metrics.append({
                'Kelas': f'{get_category_label(cls)}',
                'Sampel': mask.sum(),
                'Akurasi': f'{class_acc:.4f}',
                'Presisi': f'{class_prec:.4f}',
                'Recall': f'{class_rec:.4f}',
                'F1-Score': f'{class_f1:.4f}'
            })
        
        metrics_df = pd.DataFrame(class_metrics)
        st.dataframe(metrics_df, width='stretch')
        
        st.markdown("---")
        
        # Laporan Klasifikasi
        st.subheader("📋 Laporan Klasifikasi")
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        report_text = classification_report(y_true, y_pred, zero_division=0)
        st.code(report_text, language='text')

elif page == "📋 Riwayat Prediksi":
    st.title("📋 Riwayat Prediksi")
    st.markdown("---")
    
    # Inisialisasi session state untuk riwayat prediksi
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []
    
    if not st.session_state.prediction_history:
        st.info("Belum ada prediksi. Buat beberapa prediksi untuk melihatnya di sini!")
    else:
        st.subheader(f"📊 Prediksi Terbaru ({len(st.session_state.prediction_history)} total)")
        
        # Tampilkan riwayat sebagai dataframe
        history_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history_df, width='stretch')
        
        st.markdown("---")
        
        # Statistik ringkasan
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Prediksi", len(st.session_state.prediction_history))
        with col2:
            avg_confidence = history_df['Kepercayaan'].mean() * 100
            st.metric("Kepercayaan Rata-rata", f"{avg_confidence:.2f}%")
        with col3:
            most_common = history_df['Kategori_Diprediksi'].mode()[0] if len(history_df) > 0 else "N/A"
            st.metric("Kelas Paling Umum", most_common)
        
        st.markdown("---")
        
        # Ekspor riwayat
        st.subheader("💾 Ekspor Riwayat")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            csv = history_df.to_csv(index=False)
            st.download_button(
                label="📥 Unduh sebagai CSV",
                data=csv,
                file_name=f"riwayat_prediksi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with col2:
            json_data = history_df.to_json(orient='records', indent=2)
            st.download_button(
                label="📥 Unduh sebagai JSON",
                data=json_data,
                file_name=f"riwayat_prediksi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
        
        with col3:
            if st.button("🗑️ Bersihkan Riwayat", use_container_width=True):
                st.session_state.prediction_history = []
                st.rerun()

elif page == "🔬 Analisis Cluster":
    st.title("🔬 Analisis Cluster Pelanggan & Insights")
    st.markdown("---")
    
    st.info("""
    Analisis ini membagi pelanggan bank menjadi 4 kelompok berbeda berdasarkan perilaku transaksi mereka, 
    profesi, dan karakteristik akun. Setiap cluster mewakili segmen pelanggan unik dengan pola keuangan 
    dan profil risiko yang berbeda.
    """)
    
    # Pilihan Cluster
    col1, col2 = st.columns([3, 1])
    with col1:
        cluster_names = [f"{CLUSTER_PROFILES[i]['name']}" for i in range(4)]
        selected_cluster = st.selectbox("Pilih Cluster untuk Melihat Detail", cluster_names)
        cluster_id = cluster_names.index(selected_cluster)
    
    st.markdown("---")
    
    cluster_data = CLUSTER_PROFILES[cluster_id]
    
    # Metrik Ringkasan Cluster
    st.subheader("📊 Metrik Ringkasan Cluster")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Ukuran Cluster", f"{cluster_data['size']:,} pelanggan")
    with col2:
        st.metric("Saldo Rata-rata", f"${cluster_data['avg_balance']:,}")
    with col3:
        st.metric("Usia Rata-rata", f"{cluster_data['avg_age']:.1f} tahun")
    with col4:
        st.metric("Saluran Utama", cluster_data['channel'])
    with col5:
        risk_color = "🔴" if "TINGGI" in cluster_data['risk_level'] else "🟡" if "Sedang" in cluster_data['risk_level'] else "🟢"
        st.metric("Tingkat Risiko", f"{risk_color} {cluster_data['risk_level']}")
    
    st.markdown("---")
    
    # Informasi Detail
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🔹 Karakteristik Utama")
        for char in cluster_data['characteristics']:
            st.write(f"• {char}")
        
        st.subheader("💼 Profesi Dominan")
        st.write(f"**{cluster_data['professions']}**")
    
    with col2:
        st.subheader("📈 Profil")
        profile_info = f"""
        | Metrik | Nilai |
        |--------|-------|
        | Transaksi Rata-rata | ${cluster_data['avg_transaction']:,.0f} |
        | Saldo Rata-rata | ${cluster_data['avg_balance']:,} |
        | Saluran Utama | {cluster_data['channel']} |
        | Nilai Bisnis | {cluster_data['business_value']} |
        | Karakter | {cluster_data['character']} |
        | Risiko Fraud | {cluster_data['risk_level']} |
        """
        st.markdown(profile_info)
    
    st.markdown("---")
    
    # Strategi Bisnis
    st.subheader("🎯 Strategi Bisnis & Fokus Produk")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.write("**Produk yang Direkomendasikan:**")
        for product in cluster_data['business_focus']:
            st.write(f"✓ {product}")
    
    with col2:
        st.write("**Langkah-Langkah Keamanan:**")
        for security in cluster_data['security_measures']:
            st.write(f"🔒 {security}")
    
    st.markdown("---")
    
    # Penilaian Risiko
    st.subheader("⚠️ Penilaian Risiko")
    
    if cluster_id == 2:  # Cluster 3 - Risiko Tinggi
        st.error("""
        **🚨 CLUSTER RISIKO FRAUD TINGGI**
        
        Cluster ini menunjukkan karakteristik kerentanan fraud yang tinggi:
        - Ketergantungan berat pada saluran online
        - Saldo rendah dengan transaksi sering
        - Potensi kompromi kredensial tinggi
        - Pola login yang mungkin anomali
        
        **Strategi Mitigasi:**
        - Sistem deteksi fraud berbasis ML real-time
        - Autentikasi multi-faktor wajib
        - Device fingerprinting dan analitik perilaku
        - Monitoring kecepatan transaksi
        - Mekanisme alert langsung
        """)
    elif cluster_id == 1 or cluster_id == 3:  # Cluster 2 dan 4 - Nilai Tinggi
        st.success("""
        **💎 SEGMEN PELANGGAN BERNILAI TINGGI**
        
        Cluster ini mewakili pelanggan premium dengan:
        - Saldo akun besar
        - Pola transaksi stabil
        - Potensi nilai bisnis tinggi
        
        **Strategi Prioritas:**
        - Layanan perbankan premium
        - Relationship manager dedicated
        - Fokus manajemen kekayaan
        - Penawaran produk eksklusif
        """)
    else:  # Cluster 1 - Konservatif
        st.warning("""
        **💼 SEGMEN PELANGGAN KONSERVATIF**
        
        Cluster ini mewakili pelanggan stabil namun konservatif dengan:
        - Saldo akun sedang
        - Pola transaksi rutin
        - Preferensi perbankan tradisional (ATM)
        
        **Strategi Engagement:**
        - Fokus pada keamanan dan stabilitas
        - Produk tabungan dan pensiun
        - Outreach edukatif
        - Transformasi digital bertahap
        """)
    
    st.markdown("---")
    
    # Perbandingan dengan cluster lain
    st.subheader("📊 Matriks Perbandingan Cluster")
    
    comparison_data = {
        'Cluster': [CLUSTER_PROFILES[i]['name'].split(':')[1].strip() for i in range(4)],
        'Ukuran': [CLUSTER_PROFILES[i]['size'] for i in range(4)],
        'Saldo Rata-rata': [f"${CLUSTER_PROFILES[i]['avg_balance']:,}" for i in range(4)],
        'Tingkat Risiko': [CLUSTER_PROFILES[i]['risk_level'] for i in range(4)],
        'Nilai Bisnis': [CLUSTER_PROFILES[i]['business_value'] for i in range(4)],
        'Saluran Utama': [CLUSTER_PROFILES[i]['channel'] for i in range(4)]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, width='stretch')
    
    st.markdown("---")
    
    # Visualisasi
    st.subheader("📈 Distribusi Ukuran Cluster")
    
    sizes = [CLUSTER_PROFILES[i]['size'] for i in range(4)]
    labels = [CLUSTER_PROFILES[i]['name'].split(':')[1].strip() for i in range(4)]
    colors = ['#8b4789', '#3498db', '#2ecc71', '#f39c12']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    ax.set_title('Distribusi Pelanggan di Cluster', fontsize=14, fontweight='bold')
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(10)
        autotext.set_weight('bold')
    
    plt.tight_layout()
    safe_pyplot(fig)
    
    st.markdown("---")
    
    # Distribusi Saldo
    st.subheader("💰 Saldo Rata-rata per Cluster")
    
    balances = [CLUSTER_PROFILES[i]['avg_balance'] for i in range(4)]
    cluster_labels = [CLUSTER_PROFILES[i]['name'].split(':')[0] for i in range(4)]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(cluster_labels, balances, color=colors)
    ax.set_ylabel('Saldo Rata-rata ($)', fontsize=12)
    ax.set_title('Saldo Akun Rata-rata per Cluster', fontsize=14, fontweight='bold')
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'${int(height):,}',
                ha='center', va='bottom', fontsize=10)
    
    plt.xticks(rotation=0)
    plt.tight_layout()
    safe_pyplot(fig)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>🏦 Sistem Klasifikasi Transaksi Bank | Didukung oleh Streamlit & Random Forest</p>
        <small>© 2025 Richal Fajril | Model Klasifikasi Machine Learning</small>
    </div>
    """,
    unsafe_allow_html=True
)
