import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# =================================================================
# 1. LOAD DATASET & PREPARATION
# =================================================================
try:
    # Sesuaikan nama file jika berbeda
    df = pd.read_excel("Video Pendek Viral Numerik.xlsx")
except Exception as e:
    print(f"Error: File tidak ditemukan! {e}")
    exit()

# Menentukan target: Viral jika views berada di top 25% (Quantile 0.75)
threshold = df['views_total'].quantile(0.75)
df['target'] = df['views_total'].apply(lambda x: 'viral' if x >= threshold else 'tidak_viral')

# Definisi kolom
num_cols = ['duration_sec', 'hook_strength_score', 'views_first_hour', 'retention_rate', 'first_3_sec_engagement']
cat_cols = ['niche', 'music_type']

X = df[num_cols + cat_cols]
y = df['target']

# Encode target label (viral = 1, tidak_viral = 0 atau sebaliknya tergantung urutan abjad)
target_le = LabelEncoder()
y_encoded = target_le.fit_transform(y)

# =================================================================
# 2. TRAIN-TEST SPLIT (Mencegah Data Leakage)
# =================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.20, random_state=52)

X_train = X_train.copy()
X_test = X_test.copy()

# =================================================================
# 3. PREPROCESSING (ENCODING & SCALING)
# =================================================================

# A. Label Encoding untuk Fitur Kategorikal
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    le.fit(X_train[col])
    X_train[col] = le.transform(X_train[col])
    X_test[col] = le.transform(X_test[col])
    encoders[col] = le

# B. Scaling untuk Fitur Numerik (Hanya fit pada data training)
scaler = StandardScaler()
scaler.fit(X_train[num_cols])

X_train_num_scaled = scaler.transform(X_train[num_cols])
X_test_num_scaled = scaler.transform(X_test[num_cols])

# C. Menggabungkan Kembali Fitur
X_train_final = np.hstack([X_train_num_scaled, X_train[cat_cols].values])
X_test_final = np.hstack([X_test_num_scaled, X_test[cat_cols].values])

# =================================================================
# 4. TRAINING MODEL
# =================================================================
model = GaussianNB()
model.fit(X_train_final, y_train)

# Hitung Akurasi untuk ditampilkan di GUI
y_pred = model.predict(X_test_final)
skor_akurasi = accuracy_score(y_test, y_pred) * 100

# =================================================================
# 5. GUI TKINTER
# =================================================================
root = tk.Tk()
root.title("AI Prediktor Viral Video")
root.geometry("520x900")

style = ttk.Style()
style.configure("TLabel", font=("Arial", 9))
style.configure("Header.TLabel", font=("Arial", 12, "bold"))

frame = ttk.Frame(root, padding=25)
frame.pack(fill="both", expand=True)

ttk.Label(frame, text="ANALISIS POTENSI VIRAL", style="Header.TLabel").pack(pady=(0, 5))
ttk.Label(frame, text="DENGAN ALGORITMA GAUSSAIAN NAIVE BAYES", style="Header.TLabel").pack(pady=(0, 5))
ttk.Label(frame, text=f"Akurasi Model: {skor_akurasi:.2f}%", foreground="#27ae60", font=("Arial", 10, "bold")).pack(pady=(0, 20))

labels_info = {
    'niche': ('Topik/Niche Video', 'Pilih kategori konten video Anda'),
    'music_type': ('Jenis Musik Background', 'Pilih jenis musik yang digunakan'),
    'duration_sec': ('Durasi Video (Detik)', 'Masukkan angka (Saran: 5 - 60)'),
    'hook_strength_score': ('Skor Kekuatan Hook', 'Rentang nilai: 1 - 100'),
    'views_first_hour': ('Views 1 Jam Pertama', 'Jumlah penonton di awal upload'),
    'retention_rate': ('Rasio Retensi (%)', 'Persentase rata-rata durasi tonton (1-100)'),
    'first_3_sec_engagement': ('Interaksi 3 Detik Awal (%)', 'Persentase like/komen di 3 detik awal (1-100)')
}

entries = {}

def create_form():
    # Bagian Kategorikal
    for col in cat_cols:
        title, hint = labels_info[col]
        ttk.Label(frame, text=title, font=("Arial", 9, "bold")).pack(anchor="w", pady=(10, 0))
        ttk.Label(frame, text=hint, font=("Arial", 8), foreground="gray").pack(anchor="w")
        
        combo = ttk.Combobox(frame, values=list(encoders[col].classes_), state="readonly")
        combo.pack(fill="x", pady=(2, 5))
        entries[col] = combo

    # Bagian Numerik
    for col in num_cols:
        title, hint = labels_info[col]
        ttk.Label(frame, text=title, font=("Arial", 9, "bold")).pack(anchor="w", pady=(10, 0))
        ttk.Label(frame, text=hint, font=("Arial", 8), foreground="gray").pack(anchor="w")
        
        ent = ttk.Entry(frame)
        ent.pack(fill="x", pady=(2, 5))
        entries[col] = ent

create_form()

# =================================================================
# 6. FUNGSI PREDIKSI & LOGIKA SARAN
# =================================================================
def predict_viral():
    try:
        # Validasi Input
        for key, entry in entries.items():
            if not entry.get():
                raise ValueError(f"Kolom '{labels_info[key][0]}' tidak boleh kosong!")

        # 1. Proses Kategorikal
        cat_data = []
        for col in cat_cols:
            val = entries[col].get()
            cat_data.append(encoders[col].transform([val])[0])

        # 2. Proses Numerik & Scaling
        num_values = []
        for col in num_cols:
            val = float(entries[col].get())
            if col in ['hook_strength_score', 'retention_rate', 'first_3_sec_engagement']:
                if not (0 <= val <= 100):
                    raise ValueError(f"Nilai {labels_info[col][0]} harus antara 0-100")
            num_values.append(val)
        
        num_scaled = scaler.transform([num_values])[0]

        # 3. Gabungkan & Prediksi
        final_features = np.hstack([num_scaled, cat_data]).reshape(1, -1)
        probabilities = model.predict_proba(final_features)[0]
        
        # Cari index label 'viral' secara dinamis
        idx_viral = list(target_le.classes_).index('viral')
        persentase_viral = probabilities[idx_viral] * 100

        # 4. Logika Hasil & Saran Dinamis
        if persentase_viral >= 50:
            hasil_teks = "🔥 POTENSI VIRAL TINGGI"
            pesan = f"Peluang viral: {persentase_viral:.2f}%\n\nSaran: Pertahankan kualitas konten dan posting di jam sibuk!"
        else:
            hasil_teks = "🧊 KURANG BERPOTENSI"
            
            # Analisis kekurangan berdasarkan input
            saran_list = []
            if float(entries['hook_strength_score'].get()) < 70:
                saran_list.append("- Hook terlalu lemah. Coba gunakan teks atau visual mengejutkan di 1 detik pertama.")
            if float(entries['retention_rate'].get()) < 60:
                saran_list.append("- Retensi rendah. Pastikan isi video padat dan tidak bertele-tele.")
            if float(entries['first_3_sec_engagement'].get()) < 50:
                saran_list.append("- Interaksi awal rendah. Ajak audiens berinteraksi (CTA) lebih cepat.")
            
            if not saran_list:
                saran_list.append("- Niche atau musik mungkin kurang relevan dengan tren saat ini.")
            
            pesan_saran = "\n".join(saran_list)
            pesan = f"Peluang viral: {persentase_viral:.2f}%\n\nHal yang perlu diperbaiki:\n{pesan_saran}"

        messagebox.showinfo("Hasil Analisis AI", f"Kesimpulan: {hasil_teks}\n\n{pesan}")

    except ValueError as ve:
        messagebox.showerror("Kesalahan Input", str(ve))
    except Exception as e:
        messagebox.showerror("Error", f"Sistem bermasalah: {str(e)}")

# =================================================================
# 7. TOMBOL AKSI
# =================================================================
btn_predict = ttk.Button(frame, text="CEK POTENSI VIRAL SEKARANG", command=predict_viral)
btn_predict.pack(pady=40, fill="x")

ttk.Label(frame, text="*Model dilatih menggunakan data historis konten video", 
          font=("Arial", 7, "italic"), foreground="gray").pack()

root.mainloop()