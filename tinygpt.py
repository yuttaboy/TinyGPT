

import os
import math
import time
import torch
import torch.nn as nn
from torch.nn import functional as F

from transformer_blocks import TransformerBlock

# -------------------------------------------------------------------
# KONFIGURASI UMUM
# -------------------------------------------------------------------
CORPUS_PATH = "corpus.txt"
BLOCK_SIZE = 64          # panjang konteks (jumlah token yang dilihat sekaligus)
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 4
DROPOUT = 0.1
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
MAX_ITERS = 1500
EVAL_INTERVAL = 200
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)


# =====================================================================
# BAGIAN 1 : TOKENIZER
# Soal poin 3 meminta mencoba beberapa pendekatan mode tokenisasi.
# Di sini disediakan 3 mode: 'char', 'word', dan 'bpe' (SentencePiece).
# =====================================================================

class CharTokenizer:
    """Tokenisasi per karakter. Vocab sangat kecil, granularitas paling halus."""

    name = "char"

    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


class WordTokenizer:
    """Tokenisasi per kata (split spasi + tanda baca sederhana)."""

    name = "word"

    def __init__(self, text: str):
        import re
        # Pisahkan kata dan tanda baca sebagai token terpisah
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        vocab = sorted(set(tokens))
        self.stoi = {w: i for i, w in enumerate(vocab)}
        self.itos = {i: w for i, w in enumerate(vocab)}
        self.vocab_size = len(vocab)
        self._pattern = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def encode(self, text: str):
        tokens = self._pattern.findall(text)
        return [self.stoi[t] for t in tokens if t in self.stoi]

    def decode(self, ids):
        words = [self.itos[i] for i in ids]
        # Gabungkan kembali dengan spasi (sederhana, tidak sempurna utk tanda baca)
        return " ".join(words)


class BPETokenizer:
    """
    Tokenisasi subword menggunakan SentencePiece (algoritma BPE/Unigram).
    Ini adalah pendekatan yang dipakai oleh model-model GPT modern.
    Akan menghasilkan file tokenizer.model & tokenizer.vocab.
    """

    name = "bpe"

    def __init__(self, text: str, vocab_size: int = 500,
                 model_prefix: str = "tokenizer"):
        import sentencepiece as spm

        tmp_corpus = "_bpe_train_tmp.txt"
        with open(tmp_corpus, "w", encoding="utf-8") as f:
            f.write(text)

        spm.SentencePieceTrainer.train(
            input=tmp_corpus,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        )
        os.remove(tmp_corpus)

        self.sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text: str):
        return self.sp.encode(text, out_type=int)

    def decode(self, ids):
        return self.sp.decode(ids)


def build_tokenizer(mode: str, text: str):
    """Factory function untuk memilih tokenizer berdasarkan mode."""
    if mode == "char":
        return CharTokenizer(text)
    elif mode == "word":
        return WordTokenizer(text)
    elif mode == "bpe":
        return BPETokenizer(text, vocab_size=500)
    else:
        raise ValueError(f"Mode tokenizer '{mode}' tidak dikenali. Pilih: char/word/bpe")


# =====================================================================
# BAGIAN 2 : MODEL TINY GPT
# =====================================================================

class TinyGPT(nn.Module):
    """
    Arsitektur GPT kecil (decoder-only transformer):
        token embedding + positional embedding
        -> N x TransformerBlock
        -> LayerNorm
        -> Linear (head) -> distribusi probabilitas token berikutnya
    """

    def __init__(self, vocab_size: int, block_size: int = BLOCK_SIZE,
                 embed_dim: int = EMBED_DIM, num_heads: int = NUM_HEADS,
                 num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()
        self.block_size = block_size

        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(block_size, embed_dim)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, block_size, dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_emb(idx)                              # (B, T, C)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.pos_emb(pos)                                 # (T, C)
        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)                                       # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int = None):
        """Generate token baru secara autoregressive (satu per satu)."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


# =====================================================================
# BAGIAN 3 : DATA LOADER SEDERHANA
# =====================================================================

def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, device, eval_iters=50):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# =====================================================================
# BAGIAN 4 : TRAINING PIPELINE UNTUK SATU MODE TOKENIZER
# =====================================================================

def train_one_setup(mode: str, text: str, max_iters: int = MAX_ITERS):
    print(f"\n{'=' * 60}")
    print(f"  TRAINING DENGAN TOKENIZER MODE: {mode.upper()}")
    print(f"{'=' * 60}")

    tokenizer = build_tokenizer(mode, text)
    print(f"Ukuran vocabulary ({mode}) : {tokenizer.vocab_size}")

    ids = tokenizer.encode(text)
    data = torch.tensor(ids, dtype=torch.long)
    print(f"Total token hasil encode  : {len(data)}")

    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    block_size = min(BLOCK_SIZE, len(val_data) - 2)  # jaga2 kalau corpus kecil utk mode word/bpe
    model = TinyGPT(vocab_size=tokenizer.vocab_size, block_size=block_size).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Jumlah parameter model    : {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    start_time = time.time()
    history = []
    for it in range(max_iters):
        x, y = get_batch(train_data, block_size, BATCH_SIZE, DEVICE)
        logits, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if it % EVAL_INTERVAL == 0 or it == max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, block_size, BATCH_SIZE, DEVICE)
            history.append((it, losses["train"], losses["val"]))
            print(f"  iter {it:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")

    elapsed = time.time() - start_time
    print(f"Waktu training: {elapsed:.1f} detik")

    # Generate contoh teks
    seed_ids = tokenizer.encode("Algoritma adalah")
    if len(seed_ids) == 0:
        seed_ids = ids[:5]
    context = torch.tensor([seed_ids], dtype=torch.long, device=DEVICE)
    generated = model.generate(context, max_new_tokens=80, temperature=0.8, top_k=40)
    generated_text = tokenizer.decode(generated[0].tolist())

    return {
        "mode": mode,
        "vocab_size": tokenizer.vocab_size,
        "n_params": n_params,
        "history": history,
        "final_train_loss": history[-1][1],
        "final_val_loss": history[-1][2],
        "elapsed_sec": elapsed,
        "sample_text": generated_text,
    }


# =====================================================================
# BAGIAN 5 : MAIN - JALANKAN EKSPERIMEN UNTUK BEBERAPA MODE TOKENIZER
# =====================================================================

def main():
    if not os.path.exists(CORPUS_PATH):
        raise FileNotFoundError(
            f"File '{CORPUS_PATH}' tidak ditemukan. "
            "Pastikan corpus.txt ada di folder yang sama dengan tinygpt.py"
        )

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Device yang digunakan : {DEVICE}")
    print(f"Panjang corpus (kata) : {len(text.split())}")
    print(f"Panjang corpus (char) : {len(text)}")

    modes_to_try = ["char", "word", "bpe"]
    results = []
    for mode in modes_to_try:
        try:
            result = train_one_setup(mode, text)
            results.append(result)
        except Exception as e:
            print(f"[!] Mode '{mode}' gagal dijalankan: {e}")

    # ------------------- RINGKASAN PERBANDINGAN -------------------
    print(f"\n{'=' * 60}")
    print("  RINGKASAN PERBANDINGAN ANTAR MODE TOKENIZER")
    print(f"{'=' * 60}")
    print(f"{'Mode':<8}{'Vocab':<10}{'Params':<12}{'TrainLoss':<12}{'ValLoss':<10}{'Waktu(s)':<10}")
    for r in results:
        print(f"{r['mode']:<8}{r['vocab_size']:<10}{r['n_params']:<12,}"
              f"{r['final_train_loss']:<12.4f}{r['final_val_loss']:<10.4f}{r['elapsed_sec']:<10.1f}")

    print("\nContoh hasil generate teks per mode:")
    for r in results:
        print(f"\n--- Mode: {r['mode']} ---")
        print(r["sample_text"])

    return results


if __name__ == "__main__":
    main()
