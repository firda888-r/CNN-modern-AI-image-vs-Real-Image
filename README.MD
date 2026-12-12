
# Klasifikasi Karya Asli vs Gambar AI

Repositori ini berisi **tugas kuliah** mata kuliah Deep Learning: mengklasifikasi gambar menjadi **karya asli** atau **gambar buatan AI** dengan **transfer learning**.

Dua model dibandingkan: **ResNet-50** dan **ViT-B/16**.

## Apa yang digunakan

| Bagian | Yang dipakai |
|---|---|
| Bahasa dan library | Python, PyTorch, torchvision, scikit-learn, pandas, matplotlib, seaborn |
| Tempat menjalankan | Google Colab (GPU T4) |
| Dataset | [AI vs Human Generated Dataset](https://www.kaggle.com/competitions/detect-ai-vs-human-generated-images) (Kaggle, Kausthub Kannan) |
| Model | ResNet-50 dan ViT-B/16, bobot pretrained ImageNet |
| Metode | Transfer learning dengan feature extraction |
| Optimizer | AdamW, learning rate 0,001 |
| Metrik | Accuracy, precision, recall, F1, confusion matrix |

## Tahapan

**1. Siapkan data**
- Dataset punya dua kelas: karya asli (8.288 gambar) dan gambar AI (10.330 gambar).
- Dicek file rusak (0) dan duplikat identik (19 dihapus), sisa **18.599 gambar**.
- Data **tidak di-balance** (tanpa oversampling, downsampling, class weight, maupun augmentasi), sesuai aturan tugas.

**2. Bagi data**
- 70% latihan (13.019), 15% validation (2.789), 15% test (2.791).
- Pembagian *stratified* (perbandingan asli dan AI sama di tiap bagian), seed 42.

**3. Preprocessing**
- Gambar di-resize (232 untuk ResNet-50, 256 untuk ViT), dipotong tengah jadi 224 × 224, lalu dinormalisasi dengan angka standar ImageNet.
- Ukuran resize mengikuti checkpoint tiap model.

**4. Siapkan model (transfer learning)**
- Ambil model pretrained ImageNet.
- **Backbone dibekukan**, hanya dipakai untuk mengubah gambar jadi ciri (feature extraction).
- Pasang **head** baru: pooling lalu satu layer Linear dengan 2 keluaran (asli atau AI).

**5. Alur satu gambar**

ResNet-50:
```
224×224×3 → convolution + max pooling → blok residual (Layer 1 sampai 4)
→ 2048×7×7 → GAP → 2.048 angka → Linear → 2 skor
```

ViT-B/16:
```
224×224×3 → potong jadi 196 patch → embedding 768 angka per patch
→ 12 blok Transformer → 196×768 → GAP → 768 angka → Linear → 2 skor
```

GAP (Global Average Pooling) merata-ratakan tiap channel atau token jadi satu angka.

**6. Latih head**
- Hanya head yang dilatih (4.098 parameter di ResNet-50, 1.538 di ViT-B/16).
- Maksimal 8 epoch, ada early stopping: berhenti jika val loss tidak membaik 2 epoch berturut-turut.
- Bobot dari epoch terbaik dipakai.

**7. Evaluasi**
- Model diuji **satu kali** di data test.
- Hasilnya dihitung jadi accuracy, precision, recall, F1, dan confusion matrix.

## Hasil (data test, head GAP)

| Model | Accuracy | Precision | Recall | F1 | Test loss |
|---|---|---|---|---|---|
| ViT-B/16 | 0,922 | 0,928 | 0,933 | 0,930 | 0,198 |
| ResNet-50 | 0,913 | 0,918 | 0,925 | 0,922 | 0,211 |

ViT-B/16 sedikit lebih baik, tapi selisihnya kecil dan hanya dari satu kali percobaan. Dengan backbone beku saja, accuracy kedua model sudah di atas 91%.

## Kekurangan

- Satu kali percobaan, selisih antar model kecil.
- Backbone tidak di-fine-tuning.
- Tanpa class weight dan augmentasi, data tidak di-balance.
- Gambar diperkecil ke 224 × 224, jadi detail halus bisa hilang.

## Cara menjalankan

1. Unduh dataset dari Kaggle dan simpan di Google Drive.
2. Buka notebook di Google Colab, aktifkan GPU (T4).
3. Sesuaikan path dataset, lalu jalankan semua sel dari atas ke bawah.

## Penulis

[Nama] · [NIM] · [Kelas / Kelompok]
