# utils_embedding.py
# Skema 2 "Tokenizer": tokenizer subword IndoBERT + embedding layer IndoBERT pre-trained yang difrozen
# Dipakai oleh TextCNN (5b) dan BiLSTM (6b). Hanya tokenizer dan tabel embedding token
# (word_embeddings, 768-dim) yang diambil
# Encoder transformer-nya dibuang, serta tidak ada fine-tuning
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "indobenchmark/indobert-base-p1"

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer_and_frozen_embedding(model_name=MODEL_NAME):
    # Return (tokenizer, frozen_embedding). Embedding: nn.Embedding (vocab_subword x 768), difrozen
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bert = AutoModel.from_pretrained(model_name)
    weight = bert.get_input_embeddings().weight.detach().clone()
    del bert
    emb = nn.Embedding.from_pretrained(weight, freeze=True, padding_idx=tokenizer.pad_token_id)
    emb.weight.requires_grad = False
    return tokenizer, emb


def subword_ids(texts, tokenizer, max_len):
    # Id subword tanpa token khusus ([CLS]/[SEP]), dipotong ke max_len. Return: list of list[int]
    return tokenizer(list(texts), add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
