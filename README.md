# Prediksi Suhu Udara dengan RNN dan LSTM

Proyek GSLC Deep Learning: membandingkan SimpleRNN dan LSTM untuk memprediksi suhu udara 1 jam ke depan dari data cuaca 24 jam terakhir.

Penulis: ______________________
Notebook: [Google Colab](https://colab.research.google.com/drive/1NPVK040JRHeN-VMF_bYMfAKyx-m47iIb?usp=sharing)

---

## 1. Introduction

Recurrent Neural Network (RNN) dirancang untuk data yang urutannya penting, karena punya hidden state yang membawa informasi dari langkah sebelumnya. LSTM adalah varian RNN yang punya cell state dan tiga gate (forget, input, output) untuk mengatur informasi mana yang disimpan atau dibuang, dan dirancang untuk mengatasi masalah ketergantungan jangka panjang.

Proyek ini menerapkan keduanya ke satu kasus nyata (prediksi suhu) lalu membandingkan hasilnya dengan baseline sederhana.

## 2. Case Description

**Masalah:** prediksi suhu udara satu jam berikutnya berdasarkan suhu 24 jam terakhir (time series forecasting).

**Kenapa cocok untuk RNN/LSTM:** suhu adalah data berurutan, nilai jam ini dipengaruhi jam-jam sebelumnya.

**Setup:**

| Item | Nilai |
|---|---|
| Input | 24 jam suhu terakhir (24 time step, 1 fitur) |
| Target | Suhu 1 jam setelah window (`HORIZON = 1`) |
| Metrik | MAE dalam °C (data test) |
| Pembanding | Baseline: tebak suhu jam berikutnya sama dengan suhu jam terakhir |

## 3. Data Description

**Dataset:** Jena Climate, data cuaca dari stasiun cuaca Max Planck Institute for Biogeochemistry, Jena, Jerman. Subset yang dipakai disiapkan François Chollet untuk buku *Deep Learning with Python* dan dipakai di tutorial resmi TensorFlow.

**Sumber unduhan:** https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip

| Item | Nilai |
|---|---|
| Rentang waktu | 2009-2016 (versi tutorial TensorFlow) |
| Interval asli | Tiap 10 menit |
| Ukuran asli | 420.551 baris x 15 kolom (Date Time + 14 fitur cuaca seperti suhu, tekanan, kelembapan, angin) |
| Setelah diambil per jam | 70.091 baris |
| Kolom yang dipakai | `T (degC)` saja (univariate) |

Statistik suhu (per jam): rata-rata 9,45 °C, std 8,42 °C, minimum -22,76 °C, maksimum 37,28 °C.

**Preprocessing:**
1. Ambil 1 data per jam (`df[5::6]`).
2. Split berdasarkan urutan waktu (tanpa diacak): 70% train (49.063), 15% validation (10.514), 15% test (10.514).
3. Normalisasi z-score memakai mean dan std dari data train saja (mean 9,108 dan std 8,655), supaya tidak ada kebocoran informasi dari data yang lebih baru.
4. Windowing: input 24 jam, target 1 jam setelah window, batch size 64.

## 4. Performance Analysis

**Model** (arsitektur sama supaya adil): 1 layer (SimpleRNN atau LSTM, 32 unit) + Dense(1). Loss MSE, optimizer Adam (learning rate 0,001), maksimal 15 epoch dengan EarlyStopping (patience 3, pantau `val_loss`, bobot terbaik dikembalikan).

| Model | Jumlah parameter | MAE test (°C) |
|---|---|---|
| Baseline (suhu terakhir) | - | 0,675 |
| SimpleRNN | 1.121 (dihitung manual) | 0,477 |
| LSTM | 4.385 | 0,492 |

MAE validation baseline: 0,722 °C.

**Analisis:**
- Kedua model mengalahkan baseline. Dibanding baseline, MAE turun sekitar 29% (SimpleRNN) dan 27% (LSTM).
- SimpleRNN dan LSTM hampir sama. Selisihnya 0,015 °C, dan SimpleRNN sedikit lebih kecil. Dari hasil ini tidak bisa disimpulkan bahwa LSTM lebih baik.
- Dugaan (belum diuji): dengan window 24 jam dan target 1 jam ke depan, ketergantungan jangka panjang yang jadi keunggulan LSTM mungkin tidak terlalu berperan.

**Keterbatasan:**
- Hasil dari satu kali run dengan satu seed (42), tidak ada pengulangan, jadi variasi antar run belum diketahui.
- Hanya satu fitur (suhu). Fitur lain seperti tekanan dan kelembapan tidak dipakai.
- Hanya satu konfigurasi (window 24, horizon 1, 32 unit).

**Pengembangan:** ubah `HORIZON = 24` atau perpanjang window untuk menguji apakah LSTM unggul pada ketergantungan yang lebih panjang, ulangi dengan beberapa seed, tambah fitur, atau coba GRU.

## 5. Coding

**Environment:** Google Colab, Python, TensorFlow 2.21.0, pandas, numpy, matplotlib.

**Cara menjalankan:** buka notebook di Colab lalu pilih Runtime > Run all. Dataset didownload otomatis.

**Alur notebook:**
1. Load data
2. Ambil data per jam dan pilih kolom suhu
3. Split dan normalisasi
4. Windowing
5. Baseline
6. Latih SimpleRNN dan LSTM
7. Evaluasi dan plot

**Potongan kode penting:**

Windowing:
```python
WINDOW, HORIZON, BATCH = 24, 1, 64

def make_ds(arr, shuffle=False):
    delay = WINDOW + HORIZON - 1
    return tf.keras.utils.timeseries_dataset_from_array(
        data=arr[:-delay], targets=arr[delay:],
        sequence_length=WINDOW, batch_size=BATCH,
        shuffle=shuffle, seed=42)
```

Model:
```python
def build(layer_cls, name):
    m = tf.keras.Sequential([
        tf.keras.Input(shape=(WINDOW, 1)),
        layer_cls(32),              # SimpleRNN atau LSTM
        tf.keras.layers.Dense(1),
    ], name=name)
    m.compile(loss="mse", optimizer=tf.keras.optimizers.Adam(1e-3), metrics=["mae"])
    return m
```

Training:
```python
es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
model.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=[es])
```

---

## Referensi

- TensorFlow, [Time series forecasting](https://www.tensorflow.org/tutorials/structured_data/time_series)
- Olah, C. (2015), [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- Goodfellow, Bengio, Courville, [Deep Learning, Bab 10](https://www.deeplearningbook.org/contents/rnn.html)
