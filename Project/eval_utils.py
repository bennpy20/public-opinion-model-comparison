# Fungsi yang digunakan secara bersama-sama untuk tahap evaluasi akhir (8_TestEvaluation, 9_Comparison, 10_ErrorAnalysis)
# Rekonstruksi tokenisasi, vocabulary, collate, dan arsitektur adalah salinan persis dari notebook training
# 4a_TextCNN_Embeddings - 7b_RoBERTa_Tokenizer) -> Tidak ada pelatihan di file ini
import os, re, gc, json
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                            precision_recall_fscore_support, confusion_matrix)
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification

import config_shared as config
from utils_embedding import MODEL_NAME as INDOBERT_NAME, load_tokenizer_and_frozen_embedding, subword_ids

DATA_DIR = "data"
OUT_DIR = "outputs"
MODEL_DIR = "outputs/models"
FIG_DIR = "outputs/figures"
TEST_DIR = "outputs/test"
TABLE_DIR = "outputs/test/tables"
TEXT_COL, LABEL_COL = "text", "label"

ROBERTA_NAME = "flax-community/indonesian-roberta-base"
HF_NAMES = {"indobert": INDOBERT_NAME, "roberta": ROBERTA_NAME}

# Ukuran kernel TextCNN (sama dengan 4a/4b). NUM_FILTERS dan LSTM_HIDDEN diturunkan dari config.HIDDEN_SIZE
KERNEL_SIZES = (3, 4, 5)


# Daftar 8 kombinasi (urutan: TextCNN baseline dulu di tiap skema, supaya pembanding ada lebih dulu)
# ----------------------------------------------------------------------------------------
_MODEL_DISPLAY = {"textcnn": "TextCNN (baseline)", "bilstm": "BiLSTM", "indobert": "IndoBERT", "roberta": "RoBERTa"}
_SCHEME_FE = {1: "embeddings", 2: "tokenizer"}
_SCHEME_DISPLAY = {1: "Skema 1 (Embeddings)", 2: "Skema 2 (Tokenizer)"}

REGISTRY = []
for _kind in ("textcnn", "bilstm", "indobert", "roberta"):
    for _scheme in (1, 2):
        REGISTRY.append({
            "id": f"{_kind}_{_SCHEME_FE[_scheme]}", "kind": _kind, "scheme": _scheme,
            "model": _MODEL_DISPLAY[_kind], "feature_extraction": _SCHEME_FE[_scheme],
            "scheme_name": _SCHEME_DISPLAY[_scheme],
            "display": f"{_MODEL_DISPLAY[_kind]} - {_SCHEME_DISPLAY[_scheme]}",
        })

def get_combo(cid):
    for c in REGISTRY:
        if c["id"] == cid: return c
    raise KeyError(f"Id kombinasi tidak dikenal: {cid}")

def registry_df():
    return pd.DataFrame(REGISTRY)[["id", "model", "scheme_name", "kind", "scheme"]]

def baseline_id_for(combo):
    # Id TextCNN (baseline) pada skema yang sama
    return f"textcnn_{combo['feature_extraction']}"

def val_results_path(cid):
    return f"{OUT_DIR}/{cid}_val_results.json"

def checkpoint_path(cid):
    return f"{MODEL_DIR}/{cid}.pt"

def test_results_path(cid):
    return f"{TEST_DIR}/{cid}_test_results.json"

def test_pred_path(cid):
    return f"{TEST_DIR}/{cid}_test_predictions.csv"

def test_cm_path(cid):
    return f"{FIG_DIR}/test_cm_{cid}.png"


# Data & label
def load_label_map():
    with open(f"{DATA_DIR}/label_map.json") as f:
        label_map = json.load(f)
    labels = list(label_map.keys()) # urutan: anger, fear, joy, love, neutral, sad
    assert all(label_map[l] == i for i, l in enumerate(labels))
    return label_map, labels

def load_train_val():
    # Train dan validation saja. Test tidak dimuat di sini (dimuat terpisah oleh load_test setelah sanity check lolos)
    return pd.read_csv(f"{DATA_DIR}/train.csv"), pd.read_csv(f"{DATA_DIR}/val.csv")

def load_test():
    return pd.read_csv(f"{DATA_DIR}/test.csv")


# Encoder: tokenisasi + vocabulary (salinan persis dari notebook training)
def build_encoder(combo, train_df):
    # Return dict: encode(texts)->list[list[int]], pad_id, vocab_size, (tokenizer / emb_layer / cls_id / sep_id)
    kind, scheme = combo["kind"], combo["scheme"]
    enc = {"id": combo["id"]}

    if scheme == 1:
        # Skema 1 "Embeddings": tokenisasi level kata, vocabulary hanya dari data train
        TOKEN_RE = re.compile(config.TOKEN_PATTERN)
        def tokenize(text): return TOKEN_RE.findall(text)
        train_tokens = [tokenize(t) for t in train_df[TEXT_COL]]
        counter = Counter(tok for t in train_tokens for tok in t)
        words = sorted(w for w, c in counter.items() if c >= config.MIN_FREQ)
        if kind in ("textcnn", "bilstm"):
            SPECIALS = ["<pad>", "<unk>"]
            PAD_TOK, UNK_TOK = "<pad>", "<unk>"
            N_SPECIAL_IN_SEQ = 0
        elif kind == "indobert":
            SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
            PAD_TOK, UNK_TOK, CLS_TOK, SEP_TOK = "[PAD]", "[UNK]", "[CLS]", "[SEP]"
            N_SPECIAL_IN_SEQ = 2
        elif kind == "roberta":
            SPECIALS = ["<s>", "<pad>", "</s>", "<unk>"]
            PAD_TOK, UNK_TOK, CLS_TOK, SEP_TOK = "<pad>", "<unk>", "<s>", "</s>" # <s> = awal, </s> = akhir
            N_SPECIAL_IN_SEQ = 2
        else:
            raise ValueError(kind)
        itos = SPECIALS + words
        stoi = {w: i for i, w in enumerate(itos)}
        PAD_ID, UNK_ID = stoi[PAD_TOK], stoi[UNK_TOK]
        if N_SPECIAL_IN_SEQ:
            CLS_ID, SEP_ID = stoi[CLS_TOK], stoi[SEP_TOK]
            enc["cls_id"], enc["sep_id"] = CLS_ID, SEP_ID
        MAX_WORDS = config.MAX_LEN - N_SPECIAL_IN_SEQ # panjang total urutan tetap config.MAX_LEN di semua model

        def encode_words(tokens):
            ids = [stoi.get(t, UNK_ID) for t in tokens][:MAX_WORDS]
            return [CLS_ID] + ids + [SEP_ID] if N_SPECIAL_IN_SEQ else ids

        enc["encode"] = lambda texts: [encode_words(tokenize(t)) for t in texts]
        enc["pad_id"], enc["vocab_size"], enc["itos"] = PAD_ID, len(itos), itos
        return enc

    # Skema 2 "Tokenizer"
    if kind in ("textcnn", "bilstm"):
        # tokenizer subword IndoBERT + embedding layer IndoBERT pre-trained (frozen) -> lihat utils_embedding.py
        tokenizer, emb_layer = load_tokenizer_and_frozen_embedding(INDOBERT_NAME)
        assert not emb_layer.weight.requires_grad
        assert emb_layer.embedding_dim == config.HIDDEN_SIZE
        enc["encode"] = lambda texts: subword_ids(list(texts), tokenizer, config.MAX_LEN)
        enc["pad_id"], enc["vocab_size"] = tokenizer.pad_token_id, tokenizer.vocab_size
        enc["tokenizer"], enc["emb_layer"] = tokenizer, emb_layer
        return enc

    # IndoBERT / RoBERTa: tokenizer subword asli masing-masing (fine-tuning penuh)
    tokenizer = AutoTokenizer.from_pretrained(HF_NAMES[kind])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "[PAD]" if kind == "indobert" else "<pad>"
    # Token khusus ditambahkan otomatis oleh tokenizer; total panjang dipotong ke config.MAX_LEN
    enc["encode"] = lambda texts: tokenizer(list(texts), truncation=True, max_length=config.MAX_LEN)["input_ids"]
    enc["pad_id"], enc["vocab_size"], enc["tokenizer"] = tokenizer.pad_token_id, len(tokenizer), tokenizer
    return enc

def make_collate(pad_id):
    def collate(batch): # pad dinamis ke urutan terpanjang di batch
        L = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids); attn[i, :len(ids)] = 1
        return {"input_ids": input_ids, "attention_mask": attn,
                "labels": torch.tensor([y for _, y in batch], dtype=torch.long)}
    return collate

def make_loader(enc, df, label_map):
    # DataLoader evaluasi: batch EVAL_BATCH_SIZE, tanpa shuffle (sama dengan val_loader di notebook training)
    ids = enc["encode"](df[TEXT_COL].tolist())
    y = [label_map[l] for l in df[LABEL_COL]]
    return DataLoader(list(zip(ids, y)), batch_size=config.EVAL_BATCH_SIZE, shuffle=False,
                        collate_fn=make_collate(enc["pad_id"])), np.array(y)

# Arsitektur (salinan persis dari notebook training)
class TextCNN(nn.Module):
    # Embedding -> 3 cabang Conv1d (kernel 3/4/5) -> ReLU -> max-over-time -> Dropout -> Linear
    def __init__(self, embedding, pad_id, num_classes, num_filters, kernel_sizes, dropout):
        super().__init__()
        self.embedding, self.pad_id, self.kmax = embedding, pad_id, max(kernel_sizes)
        in_dim = embedding.embedding_dim
        self.convs = nn.ModuleList([nn.Conv1d(in_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, input_ids, attention_mask=None):
        mask = input_ids != self.pad_id
        e = self.embedding(input_ids) * mask.unsqueeze(-1) # padding dibuat nol
        if e.size(1) < self.kmax: e = F.pad(e, (0, 0, 0, self.kmax - e.size(1)))
        e = e.transpose(1, 2) # (B, dim, L)
        feats = [F.relu(conv(e)).max(dim=2).values for conv in self.convs]
        return self.fc(self.dropout(torch.cat(feats, dim=1)))

class BiLSTMClassifier(nn.Module):
    # Embedding -> BiLSTM (1 layer) -> state akhir 2 arah -> Dropout -> Linear
    def __init__(self, embedding, pad_id, hidden, num_classes, dropout):
        super().__init__()
        self.embedding, self.pad_id = embedding, pad_id
        self.lstm = nn.LSTM(embedding.embedding_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, input_ids, attention_mask=None):
        mask = input_ids != self.pad_id
        lengths = mask.sum(1).clamp(min=1).cpu()
        e = self.embedding(input_ids) * mask.unsqueeze(-1) # padding dibuat nol
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(self.dropout(torch.cat([h[0], h[1]], dim=1)))

def build_model(combo, enc, labels, label_map, device):
    # Bangun arsitektur tanpa bobot terlatih: Skema 1 dari config/acak, Skema 2 sesuai notebook
    # Bobot dimuat secara terpisah
    kind, scheme = combo["kind"], combo["scheme"]
    NUM_CLASSES = len(labels)
    PAD_ID, VOCAB_SIZE = enc["pad_id"], enc["vocab_size"]

    if kind == "textcnn":
        NUM_FILTERS = config.HIDDEN_SIZE // len(KERNEL_SIZES) # 3 x 256 = 768
        assert NUM_FILTERS * len(KERNEL_SIZES) == config.HIDDEN_SIZE
        # Skema 1: embedding acak (dilatih)
        # Skema 2: embedding IndoBERT frozen dari encoder
        emb_layer = nn.Embedding(VOCAB_SIZE, config.HIDDEN_SIZE, padding_idx=PAD_ID) if scheme == 1 else enc["emb_layer"]
        model = TextCNN(emb_layer, PAD_ID, NUM_CLASSES, NUM_FILTERS, KERNEL_SIZES, config.DROPOUT).to(device)
    elif kind == "bilstm":
        LSTM_HIDDEN = config.HIDDEN_SIZE // 2 # 2 arah x 384 = 768
        assert LSTM_HIDDEN * 2 == config.HIDDEN_SIZE
        emb_layer = nn.Embedding(VOCAB_SIZE, config.HIDDEN_SIZE, padding_idx=PAD_ID) if scheme == 1 else enc["emb_layer"]
        model = BiLSTMClassifier(emb_layer, PAD_ID, LSTM_HIDDEN, NUM_CLASSES, config.DROPOUT).to(device)
    elif scheme == 1:
        # Model dibuat dari config saja (from_config) -> bobot acak; tidak ada bobot pre-trained yang dimuat
        MODEL_NAME = HF_NAMES[kind]
        hf_config = AutoConfig.from_pretrained(MODEL_NAME) # hanya config.json (jumlah layer, head, dst)
        assert hf_config.hidden_size == config.HIDDEN_SIZE
        hf_config.vocab_size = VOCAB_SIZE # embedding mengikuti vocabulary kata dari train
        hf_config.num_labels = NUM_CLASSES
        hf_config.max_position_embeddings = config.MAX_LEN + 6 # cukup untuk token khusus & offset posisi RoBERTa
        hf_config.pad_token_id = PAD_ID
        if kind == "roberta":
            hf_config.bos_token_id, hf_config.eos_token_id = enc["cls_id"], enc["sep_id"] # <s> dan </s>
        hf_config.hidden_dropout_prob = hf_config.attention_probs_dropout_prob = hf_config.classifier_dropout = config.DROPOUT
        model = AutoModelForSequenceClassification.from_config(hf_config).to(device)
    else:
        # Skema 2: tokenizer + bobot pre-trained milik model ini, kepala klasifikasi baru, di fine-tuning penuh
        MODEL_NAME = HF_NAMES[kind]
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=NUM_CLASSES, id2label={i: l for i, l in enumerate(labels)}, label2id=label_map,
            hidden_dropout_prob=config.DROPOUT, attention_probs_dropout_prob=config.DROPOUT,
            classifier_dropout=config.DROPOUT).to(device)
    assert getattr(model, "config", None) is None or model.config.hidden_size == config.HIDDEN_SIZE
    return model

def load_checkpoint(model, path, device):
    # Muat state_dict epoch terbaik dengan strict=True (error jika ada kunci/ukuran yang tidak cocok)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model

def count_trainable(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))

# Inferensi: jalur yang sama dengan notebook (EVAL_BATCH_SIZE, autocast fp16 jika GPU, eval, no_grad)
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    use_amp = config.USE_AMP and device.type == "cuda"
    all_logits, all_pred = [], []
    for batch in loader:
        ids = batch["input_ids"].to(device); am = batch["attention_mask"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=ids, attention_mask=am)
            logits = out.logits if hasattr(out, "logits") else out
        all_pred.append(logits.argmax(1).cpu())
        all_logits.append(logits.float().cpu())
    logits = torch.cat(all_logits)
    return {"logits": logits.numpy(), "probs": torch.softmax(logits, dim=1).numpy(),
            "pred": torch.cat(all_pred).numpy()}

def free_gpu():
    # Panggil setelah referensi model/encoder dilepas (del / = None) agar memori GPU benar-benar bebas
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

# Sanity check validation
def sanity_check_validation(y_val, pred_val, val_json, tol=0.002):
    acc = float(accuracy_score(y_val, pred_val))
    f1 = float(f1_score(y_val, pred_val, average="macro", zero_division=0))
    d_acc, d_f1 = abs(acc - val_json["accuracy"]), abs(f1 - val_json["macro_f1"])
    return {"accuracy": acc, "macro_f1": f1, "expected_accuracy": val_json["accuracy"],
            "expected_macro_f1": val_json["macro_f1"], "diff_accuracy": d_acc, "diff_macro_f1": d_f1,
            "tol": tol, "ok": bool(d_acc <= tol and d_f1 <= tol)}

def diagnose(combo, enc, model, val_json):
    # Cetak pemeriksaan untuk membantu mencari penyebab jika sanity check gagal
    import transformers
    rows = [("vocab_size (rekonstruksi vs val JSON)", enc["vocab_size"], val_json.get("vocab_size")),
            ("parameter dilatih (rekonstruksi vs val JSON)", count_trainable(model), val_json.get("n_trainable_params")),
            ("config_shared sekarang == shared di val JSON", config.shared_dict() == val_json.get("shared"), True)]
    for nama, a, b in rows:
        print(f"  [{'OK ' if a == b else 'BEDA'}] {nama}: {a} | {b}")
    print(f"versi torch {torch.__version__} | transformers {transformers.__version__}")
    print("Kemungkinan penyebab: data/train.csv atau val.csv berbeda dari saat training, config_shared.py diubah,")
    print("checkpoint bukan milik kombinasi ini, atau versi library berbeda (cek kunci state_dict).")

# Metrik
def compute_metrics(y_true, y_pred, labels):
    # Semua metrik di test (sklearn, zero_division=0). y_true / y_pred berupa indeks kelas
    K = len(labels); idx = list(range(K))
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=idx, zero_division=0)
    per_class = {labels[i]: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                                "f1": round(float(f1[i]), 4), "support": int(sup[i])} for i in idx}
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist()}

def majority_baseline(train_df, y_true_str):
    # Accuracy jika selalu menebak kelas terbanyak di train, dihitung pada test
    kelas = train_df[LABEL_COL].value_counts().idxmax()
    return float((np.asarray(y_true_str) == kelas).mean()), kelas

# Bootstrap (persentil 95%)
# Indeks resample dibuat sekali dari seed -> otomatis berpasangan antar kombinasi
def make_boot_indices(n, n_boot=2000, seed=42):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))

def boot_acc_f1(y_true, y_pred, idx, K):
    # Accuracy dan Macro-F1 untuk tiap resample (vektor, tanpa loop)
    # Setara f1_score(average='macro', zero_division=0)
    t, p = np.asarray(y_true)[idx], np.asarray(y_pred)[idx] # (B, n)
    B = t.shape[0]
    acc = (t == p).mean(axis=1)
    flat = (np.arange(B)[:, None] * K * K + t * K + p).ravel()
    cm = np.bincount(flat, minlength=B * K * K).reshape(B, K, K)
    tp = np.einsum("bii->bi", cm).astype(float)
    denom = cm.sum(axis=2) + cm.sum(axis=1) # 2tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return acc, f1.mean(axis=1)

def percentile_ci(values, level=0.95):
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(values, [a, 100 - a])
    return float(lo), float(hi)

def bootstrap_summary(y_true, y_pred, K, n_boot=2000, seed=42, level=0.95):
    idx = make_boot_indices(len(y_true), n_boot, seed)
    acc, f1 = boot_acc_f1(y_true, y_pred, idx, K)
    out = {"enabled": True, "n_resamples": n_boot, "seed": seed, "ci_level": level}
    for nama, v in (("accuracy", acc), ("macro_f1", f1)):
        lo, hi = percentile_ci(v, level)
        out[nama] = {"mean": round(float(v.mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
    return out

def paired_delta(y_true, pred_a, pred_b, K, n_boot=2000, seed=42, level=0.95):
    # Selisih Macro-F1 (a - b) dengan bootstrap berpasangan (indeks resample sama untuk a dan b)
    idx = make_boot_indices(len(y_true), n_boot, seed)
    _, fa = boot_acc_f1(y_true, pred_a, idx, K)
    _, fb = boot_acc_f1(y_true, pred_b, idx, K)
    d = fa - fb
    lo, hi = percentile_ci(d, level)
    point = float(f1_score(y_true, pred_a, average="macro", zero_division=0) -
                    f1_score(y_true, pred_b, average="macro", zero_division=0))
    return {"delta": round(point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "includes_zero": bool(lo <= 0 <= hi)}

# Simpan & baca hasil test
def save_predictions(path, test_df, labels, y_true, y_pred, probs):
    df = pd.DataFrame({"index": np.arange(len(test_df)), "text": test_df[TEXT_COL].values,
                        "label_true": [labels[i] for i in y_true], "label_pred": [labels[i] for i in y_pred]})
    df["status"] = np.where(df["label_true"] == df["label_pred"], "benar", "salah")
    for j, l in enumerate(labels): df[f"prob_{l}"] = np.round(probs[:, j], 6)
    df.to_csv(path, index=False)
    return df

def load_predictions(cid):
    return pd.read_csv(test_pred_path(cid))

def load_test_results(cid):
    with open(test_results_path(cid)) as f: return json.load(f)

def plot_confusion_test(cm, labels, title, path):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    cm = np.asarray(cm)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Jumlah"); axes[0].tick_params(axis="x", rotation=45)
    ConfusionMatrixDisplay(cm_norm, display_labels=labels).plot(ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f")
    axes[1].set_title("Dinormalisasi per baris (recall)"); axes[1].tick_params(axis="x", rotation=45)
    fig.suptitle(f"Confusion Matrix - {title} (Test)")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.show(); plt.close(fig)

def add_paired_deltas(n_boot=2000, seed=42):
    # Setelah semua kombinasi dievaluasi, tambahkan selisih Macro-F1 vs TextCNN (baseline) pada skema yang sama
    # ke blok 'bootstrap' tiap JSON test
    # Di bagian ini, hanya membaca prediksi yang tersimpan, tidak menjalankan model
    _, labels = load_label_map(); K = len(labels); lab2i = {l: i for i, l in enumerate(labels)}
    hasil = {}
    for combo in REGISTRY:
        cid = combo["id"]
        if not (os.path.exists(test_results_path(cid)) and os.path.exists(test_pred_path(cid))): continue
        res = load_test_results(cid)
        if not res.get("bootstrap", {}).get("enabled"): continue
        if combo["kind"] == "textcnn":
            res["bootstrap"]["delta_macro_f1_vs_textcnn"] = None
        else:
            bid = baseline_id_for(combo)
            if not os.path.exists(test_pred_path(bid)):
                res["bootstrap"]["delta_macro_f1_vs_textcnn"] = {"reference": bid, "status": "prediksi baseline tidak tersedia"}
            else:
                a, b = load_predictions(cid), load_predictions(bid)
                assert (a["label_true"].values == b["label_true"].values).all() and (a["text"].values == b["text"].values).all()
                y = a["label_true"].map(lab2i).values
                d = paired_delta(y, a["label_pred"].map(lab2i).values, b["label_pred"].map(lab2i).values, K, n_boot, seed)
                res["bootstrap"]["delta_macro_f1_vs_textcnn"] = {"reference": bid, **d}
        with open(test_results_path(cid), "w") as f: json.dump(res, f, indent=2)
        hasil[cid] = res["bootstrap"]["delta_macro_f1_vs_textcnn"]
    return hasil

# Format Indonesia (koma desimal) & penyimpanan tabel
def fmt_id(x, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)): return ""
    if isinstance(x, (int, np.integer)): return f"{x:,}".replace(",", ".")
    return f"{x:.{nd}f}".replace(".", ",")

def fmt_table_id(df, nd=4):
    # DataFrame -> semua sel angka jadi string berkoma desimal (untuk ditampilkan)
    return df.apply(lambda col: col.map(lambda v: fmt_id(v, nd) if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) else v))

def save_table(df, name, index=True):
    # Simpan {name}.csv (titik desimal) dan {name}_id.csv (koma desimal, pemisah ';' agar terbuka benar di Excel Indonesia)
    os.makedirs(TABLE_DIR, exist_ok=True)
    df.to_csv(f"{TABLE_DIR}/{name}.csv", index=index)
    df.to_csv(f"{TABLE_DIR}/{name}_id.csv", index=index, sep=";", decimal=",")

def fmt_ci(lo, hi, nd=4):
    return f"[{fmt_id(lo, nd)}; {fmt_id(hi, nd)}]"

# Untuk analisis kesalahan: regex elemen informal sama persis dengan 2_Preprocessing.ipynb (Step 2, dict `pola`)
INFORMAL_PATTERNS = {
    "pengulangan huruf (xxx)": r"(\w)\1{2,}",
    "tanda baca berulang": r"[!?.]{2,}",
    "emotikon :( :) <3": r":\(|:\)|<3|:\'\(",
    "slang (bgt/wkwk/gpp)": r"\b(bgt|wkwk\w*|gpp|anjir)\b",
}

def has_pattern(text, pattern):
    return re.search(pattern, str(text)) is not None

LENGTH_BINS = [(0, 10, "<=10 kata"), (11, 20, "11-20 kata"), (21, 30, "21-30 kata"), (31, 10**9, ">30 kata")]

def length_group(text):
    n = len(str(text).split()) # split spasi
    for lo, hi, nama in LENGTH_BINS:
        if lo <= n <= hi: return nama
    return LENGTH_BINS[-1][2]
