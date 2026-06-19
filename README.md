# Tiny GPT dengan Mini Corpus

Proyek Data Mining ST167 — Membangun Tiny GPT dengan Mini Corpus
Universitas AMIKOM Yogyakarta

## Deskripsi

Repository ini berisi implementasi GPT kecil (decoder-only transformer)
yang dilatih dari nol menggunakan mini corpus berbahasa Indonesia
bertema **Dasar-Dasar Ilmu Komputer & Informatika** (2162 kata).

## Struktur File

| File | Deskripsi |
|---|---|
| `corpus.txt` | Mini corpus (2162 kata) topik dasar informatika |
| `transformer_blocks.py` | Implementasi Multi-Head Self-Attention, FeedForward, TransformerBlock |
| `tinygpt.py` | Model TinyGPT, 3 mode tokenizer (char/word/bpe), training & generate |
| `tokenizer.model` / `tokenizer.vocab` | Hasil training SentencePiece (mode BPE) |

## Cara Menjalankan

```bash
pip install torch sentencepiece
python tinygpt.py
```

Script akan otomatis melatih model dengan 3 mode tokenizer (char, word, bpe)
secara berurutan dan menampilkan perbandingan loss serta contoh hasil generate.

## Arsitektur Model

- Embedding dim: 128
- Jumlah head attention: 4
- Jumlah layer transformer: 4
- Block size (context length): 64
- Optimizer: AdamW, lr=3e-4
- Iterasi training: 1500 per mode tokenizer
