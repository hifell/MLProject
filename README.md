# MLProject — Multimodal Emotion Recognition pada CREMA-D

Klasifikasi emosi multimodal (audio + video) dari dataset CREMA-D, 6 kelas, dengan
split speaker-independent. Proyek skripsi.

## Model

| Modalitas | Model | Dimensi embedding |
| --- | --- | --- |
| Audio | HuBERT Base fine-tuned | 768 |
| Video | ResNet-18 fine-tuned | 512 |

Backbone dibekukan saat tahap fusion; hanya fusion head yang dilatih.

## Perbandingan tiga metode fusion

Hasil pada validation set (1.133 klip, actor-independent). Metrik utama: Macro F1.

| Metode | Jenis | Validation Macro F1 |
| --- | --- | --- |
| Gated Feature Fusion | Feature-level | 0,730068 ± 0,004460 (rerata 5 seed) |
| Weighted Late Fusion | Decision-level | 0,727581 (α = 0,675 dari validation) |
| Concatenation + MLP | Feature-level | 0,718296 ± 0,001812 (rerata 5 seed) |
| Weighted Late Fusion | Decision-level | 0,698030 (α = 0,575 dari train) |

Model yang ditetapkan untuk evaluasi final test: **Gated Feature Fusion, seed 42,
epoch 5** (`CREMAD_3_Notebook_Rapi/CREMAD-Fusion-Project/checkpoints/fusion_comparison/gated_feature_best.pt`).

### Perbandingan dengan protokol identik

Concat dan Gated dilatih ulang pada hyperparameter yang sama persis, lima seed (42–46):

| Setting | Concat | Gated | Selisih | Gated menang |
| --- | --- | --- | --- | --- |
| LR 5e-4, max epoch 50 | 0,719897 ± 0,004146 | 0,730068 ± 0,004460 | +0,010172 | 5 / 5 |
| LR 1e-3, max epoch 60 | 0,718296 ± 0,001812 | 0,724446 ± 0,004813 | +0,006150 | 4 / 5 |

Keunggulan Gated bertahan di kedua learning rate, jadi bukan artefak learning rate.
Karena besarnya bergantung pada setting, selisih yang aman diklaim adalah rentang
+0,006 sampai +0,010 poin persentase Macro F1.

## Catatan metodologis

Semua angka di atas dipilih memakai validation set, sehingga bersifat optimistis terhadap
validation set dan bukan klaim generalisasi. Test set (1.140 klip) belum dievaluasi.

Dokumentasi lengkap ada di `CREMAD_3_Notebook_Rapi/Progress ML.md`, dan laporan audit
artefak di `CREMAD_3_Notebook_Rapi/audit/audit_report.md`.

## Struktur

```
CREMAD_3_Notebook_Rapi/
├── Progress ML.md                 # dokumentasi progres eksperimen
├── 01_Audio_Experiments.ipynb     # eksperimen audio (Wav2Vec2, HuBERT, WavLM)
├── 02_Visual_Experiments.ipynb    # eksperimen visual (ResNet-18/34/50)
├── 03_Multimodal_Fusion.ipynb     # perbandingan tiga metode fusion
├── 03_Multimodal_Fusion_EXECUTED.ipynb  # versi di atas dengan output eksekusi
├── audit/                         # laporan audit + bukti perbandingan protokol sama
├── CREMAD-Audio-Project/          # manifest split train/val/test
├── CREMAD-Fusion-Project/         # embedding, checkpoint, evaluasi
└── fusion_comparison_local/       # output eksperimen standalone
```

## Menjalankan

Notebook fusion membaca artefak dari `CREMAD-Fusion-Project/`. Secara default path
menunjuk ke `/kaggle/working`; untuk eksekusi lokal, set environment variable:

```bash
CREMAD_BASE=/path/ke/CREMAD_3_Notebook_Rapi jupyter notebook
```

Butuh `torch`, `transformers`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`.
