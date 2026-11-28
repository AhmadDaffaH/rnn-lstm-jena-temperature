# Prediksi Suhu Udara dengan RNN dan LSTM

GSLC Deep Learning: membandingkan SimpleRNN dan LSTM untuk memprediksi suhu 1 jam ke depan.
Notebook: [Google Colab](https://colab.research.google.com/drive/1NPVK040JRHeN-VMF_bYMfAKyx-m47iIb?usp=sharing)

## 1. Introduction

RNN dipakai untuk data yang urutannya penting karena punya hidden state yang membawa informasi dari langkah sebelumnya. LSTM adalah varian RNN dengan cell state dan gate untuk mengatasi ketergantungan jangka panjang. Proyek ini menerapkan keduanya ke satu kasus nyata dan membandingkannya dengan baseline sederhana.

## 2. Case Description

Prediksi suhu udara 1 jam berikutnya dari suhu 24 jam terakhir (time series forecasting). Metrik: MAE (°C) pada data test. Baseline: suhu jam berikutnya dianggap sama dengan suhu jam terakhir.

## 3. Data Description

- **Dataset:** Jena Climate, data cuaca asli dari Max Planck Institute for Biogeochemistry (Jena, Jerman), 2009-2016, tiap 10 menit. Dipakai di [tutorial TensorFlow](https://www.tensorflow.org/tutorials/structured_data/time_series).
- **Ukuran:** 420.551 baris, diambil 1 data per jam jadi 70.091 baris. Kolom yang dipakai hanya `T (degC)`.
- **Split (urut waktu):** 70% train, 15% validation, 15% test.
- **Preprocessing:** normalisasi z-score dengan mean dan std dari data train, lalu window 24 jam dengan target 1 jam setelahnya.

## 4. Performance Analysis

Kedua model memakai 1 layer (32 unit) + Dense(1), loss MSE, optimizer Adam, EarlyStopping.

| Model | MAE test (°C) |
|---|---|
| Baseline | 0,675 |
| SimpleRNN | 0,477 |
| LSTM | 0,492 |

- Kedua model mengalahkan baseline (error turun sekitar 27-29%).
- SimpleRNN dan LSTM hampir sama (selisih 0,015 °C), jadi tidak bisa disimpulkan LSTM lebih baik.
- Keterbatasan: satu kali run (seed 42), satu fitur, satu konfigurasi.

## 5. Coding

Dijalankan di Google Colab (TensorFlow 2.21.0). Buka notebook lalu Runtime > Run all, dataset didownload otomatis.

```python
def build(layer_cls, name):
    m = tf.keras.Sequential([
        tf.keras.Input(shape=(24, 1)),
        layer_cls(32),              # SimpleRNN atau LSTM
        tf.keras.layers.Dense(1),
    ], name=name)
    m.compile(loss="mse", optimizer=tf.keras.optimizers.Adam(1e-3), metrics=["mae"])
    return m
```

## Referensi

- [TensorFlow: Time series forecasting](https://www.tensorflow.org/tutorials/structured_data/time_series)
- [Olah: Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
