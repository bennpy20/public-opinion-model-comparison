# File ini digunakan sebagai tempat hyperparameter yg dipakai di semua model secara bersamaan
# Dibaca oleh 8 notebook, sehingga angka konfigurasinya pasti identik di semua model

# Hanya ada beberapa hal yang memang tidak ada di salah satu model yang diatur di notebook masing-masing
# (misalnya KERNEL_SIZES hanya ada di TextCNN, jumlah layer/head hanya ada di Transformer)

SEED = 42
EPOCHS = 15  # batas maksimum epoch (bisa berhenti lebih awal oleh early stopping)
BATCH_SIZE = 32 # batch training
EVAL_BATCH_SIZE = 64 # batch validasi (tidak mempengaruhi hasil, disamakan agar rapi)
MAX_LEN = 128 # panjang total urutan input per teks (kata/subword, termasuk token khusus jika ada)

# Optimizer & jadwal learning rate (sama untuk semua model)
OPTIMIZER = "AdamW"
LR = 5e-5
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.999)
EPS = 1e-8
WARMUP_RATIO = 0.1 # 10% langkah pertama naik linear, sisanya turun linear ke 0
CLIP_NORM = 1.0 # gradient clipping
USE_AMP = True # mixed precision fp16 jika ada GPU

# Regularisasi & ukuran representasi (sama untuk semua model)
DROPOUT = 0.1
HIDDEN_SIZE = 768
# dimensi embedding = lebar vektor yang masuk ke classifier:
# - TextCNN : 3 kernel x 256 filter = 768
# - BiLSTM  : 2 arah  x 384 unit = 768
# - Transformer (IndoBERT/RoBERTa) : hidden_size = 768 (dari config)

# Vocabulary kata (Skema 1)
MIN_FREQ = 2
TOKEN_PATTERN  = r"\w+|[^\w\s]"

# Early stopping & pemilihan epoch terbaik (aturan SAMA untuk semua model)
EARLY_STOPPING = True
MONITOR = "val_macro_f1" # "val_macro_f1" (makin besar makin baik) atau "val_loss" (makin kecil makin baik)
PATIENCE = 3 # berhenti jika tidak membaik selama 3 epoch berturut-turut
MIN_DELTA = 0.0 # perbaikan minimum agar dianggap membaik
RESTORE_BEST = True # model akhir = bobot dari epoch terbaik, bukan epoch terakhir

LOSS = "CrossEntropyLoss (tanpa class weight)"


def shared_dict():
    # Dipakai untuk dicetak dan disimpan ke JSON hasil, supaya mudah diverifikasi
    return {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "eval_batch_size": EVAL_BATCH_SIZE,
            "max_len": MAX_LEN, "optimizer": OPTIMIZER, "lr": LR, "weight_decay": WEIGHT_DECAY,
            "betas": list(BETAS), "eps": EPS, "warmup_ratio": WARMUP_RATIO, "clip_norm": CLIP_NORM,
            "use_amp": USE_AMP, "dropout": DROPOUT, "hidden_size": HIDDEN_SIZE, "min_freq": MIN_FREQ,
            "loss": LOSS, "early_stopping": EARLY_STOPPING, "monitor": MONITOR,
            "patience": PATIENCE, "min_delta": MIN_DELTA, "restore_best": RESTORE_BEST}
