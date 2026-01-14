# ======================================
# PREDIKSI POTENSI VIRAL VIDEO
# Gaussian Naive Bayes + Tkinter
# ======================================

import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
import numpy as np

# ==========================
# 1. LOAD DATASET
# ==========================
df = pd.read_excel("Video Pendek Viral Numerik.xlsx")

# ==========================
# 2. DEFINISI TARGET
# ==========================
# Viral ditentukan secara relatif (kuartil 75)
threshold = df['views_total'].quantile(0.75)
df['target'] = df['views_total'].apply(
    lambda x: 'viral' if x >= threshold else 'tidak_viral'
)

# ==========================
# 3. FITUR
# ==========================
num_cols = [
    'duration_sec',
    'hook_strength_score',
    'views_first_hour',
    'retention_rate',
    'first_3_sec_engagement'
]

cat_cols = ['niche', 'music_type']

X = df[num_cols + cat_cols]
y = df['target']

# ==========================
# 4. ENCODING
# ==========================
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

target_le = LabelEncoder()
y_enc = target_le.fit_transform(y)

# ==========================
# 5. TRAIN-TEST SPLIT
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42
)

# ==========================
# 6. SCALING
# ==========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================
# 7. TRAIN MODEL
# ==========================
model = GaussianNB()
model.fit(X_train_scaled, y_train)

# ==========================
# 8. GUI TKINTER
# ==========================
root = tk.Tk()
root.title("Prediksi Potensi Viral Video")
root.geometry("480x700")

frame = ttk.Frame(root, padding=20)
frame.pack(fill="both", expand=True)

ttk.Label(
    frame,
    text="Prediktor Video Pendek (Gaussian NB)",
    font=("Arial", 14, "bold")
).pack(pady=10)

inputs = {}

def create_entry(label, column):
    ttk.Label(frame, text=label).pack(anchor="w", pady=(10, 0))
    ent = ttk.Entry(frame)
    ent.pack(fill="x")
    inputs[column] = ent

def create_combo(label, column):
    ttk.Label(frame, text=label).pack(anchor="w", pady=(10, 0))
    combo = ttk.Combobox(
        frame,
        values=list(encoders[column].classes_),
        state="readonly"
    )
    combo.pack(fill="x")
    inputs[column] = combo

# Form Input
create_combo("Niche Video", "niche")
create_combo("Jenis Musik", "music_type")
create_entry("Durasi (detik)", "duration_sec")
create_entry("Skor Hook (1–100)", "hook_strength_score")
create_entry("Views 1 Jam Pertama", "views_first_hour")
create_entry("Retention Rate (%)", "retention_rate")
create_entry("Engagement 3 Detik (%)", "first_3_sec_engagement")

# ==========================
# 9. FUNGSI PREDIKSI
# ==========================
def predict():
    try:
        raw_data = {
            'duration_sec': float(inputs['duration_sec'].get()),
            'hook_strength_score': float(inputs['hook_strength_score'].get()),
            'views_first_hour': float(inputs['views_first_hour'].get()),
            'retention_rate': float(inputs['retention_rate'].get()),
            'first_3_sec_engagement': float(inputs['first_3_sec_engagement'].get()),
            'niche': encoders['niche'].transform([inputs['niche'].get()])[0],
            'music_type': encoders['music_type'].transform([inputs['music_type'].get()])[0]
        }

        input_data = [raw_data[col] for col in (num_cols + cat_cols)]
        input_scaled = scaler.transform([input_data])

        prob = model.predict_proba(input_scaled)[0]
        idx_viral = target_le.transform(['viral'])[0]
        peluang = prob[idx_viral] * 100

        status = "VIRAL" if peluang >= 50 else "TIDAK VIRAL"

        messagebox.showinfo(
            "Hasil Prediksi",
            f"Status Prediksi : {status}\n"
            f"Peluang Viral   : {peluang:.2f}%"
        )

    except Exception as e:
        messagebox.showerror("Error", str(e))

# ==========================
# 10. BUTTON & RUN
# ==========================
ttk.Button(
    frame,
    text="HITUNG POTENSI VIRAL",
    command=predict
).pack(pady=30, fill="x")

root.mainloop()
