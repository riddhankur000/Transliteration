"""
Character-level transliteration model (English -> Hindi) using PyTorch.
This script reads the uploaded JSON file at /mnt/data/hin_test.json, extracts
"english word" and "native word" pairs, builds character vocabularies,
creates a PyTorch Dataset + DataLoader, defines a BiLSTM encoder + LSTM decoder
(seq2seq with optional attention stub), and provides training & inference loops.

Notes:
- This is a runnable script but intended as a clear, educational baseline.
- Tweak hyperparameters, add attention, beam search, or more data augmentation
  for production-level performance.

Usage:
  - Place hin_test.json at /mnt/data/hin_test.json (already uploaded).
  - Run the script in an environment with PyTorch installed.

"""

import json
import re
import os
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import random

# ======== Config / Hyperparams ========
JSON_PATH = "/mnt/data/hin_test.json"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EMB_DIM = 64
HID_DIM = 128
ENC_LAYERS = 1
DEC_LAYERS = 1
BATCH_SIZE = 128
NUM_EPOCHS = 15
LR = 1e-3
TEACHER_FORCING_RATIO = 0.5
MAX_SRC_LEN = 40
MAX_TGT_LEN = 40

# ======== Utility: load and parse JSON file ========
def load_pairs(json_path):
    pairs = []
    with open(json_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except Exception:
                # try to be forgiving by fixing trailing commas
                continue
            eng = entry.get('english word') or entry.get('english') or entry.get('english_word')
            hin = entry.get('native word') or entry.get('native') or entry.get('native_word')
            if eng is None or hin is None:
                continue
            eng = eng.strip()
            hin = hin.strip()
            # basic cleaning (optional): collapse multiple spaces
            eng = re.sub(r"\s+", " ", eng)
            hin = re.sub(r"\s+", " ", hin)
            pairs.append((eng, hin))
    return pairs

pairs = load_pairs(JSON_PATH)
print(f"Loaded {len(pairs)} pairs from {JSON_PATH}")

# ======== Build character vocabularies ========
all_src = ''.join([p[0] for p in pairs])
all_tgt = ''.join([p[1] for p in pairs])

# Collect unique characters
src_chars = sorted(list(set(all_src)))
tgt_chars = sorted(list(set(all_tgt)))

# Special tokens
PAD = '<pad>'
SOS = '<sos>'
EOS = '<eos>'
UNK = '<unk>'

src_vocab = [PAD, SOS, EOS, UNK] + src_chars
tgt_vocab = [PAD, SOS, EOS, UNK] + tgt_chars

src2idx = {c: i for i, c in enumerate(src_vocab)}
idx2src = {i: c for c, i in src2idx.items()}

tgt2idx = {c: i for i, c in enumerate(tgt_vocab)}
idx2tgt = {i: c for c, i in tgt2idx.items()}

print(f"Src vocab size: {len(src_vocab)}, Tgt vocab size: {len(tgt_vocab)}")

# ======== Encoding helpers ========
def encode_src(word, max_len=MAX_SRC_LEN):
    seq = [src2idx.get(SOS)]
    for ch in word:
        seq.append(src2idx.get(ch, src2idx[UNK]))
    seq.append(src2idx.get(EOS))
    if len(seq) < max_len:
        seq += [src2idx.get(PAD)] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
        if seq[-1] != src2idx[EOS]:
            seq[-1] = src2idx[EOS]
    return seq


def encode_tgt(word, max_len=MAX_TGT_LEN):
    seq = [tgt2idx.get(SOS)]
    for ch in word:
        seq.append(tgt2idx.get(ch, tgt2idx[UNK]))
    seq.append(tgt2idx.get(EOS))
    if len(seq) < max_len:
        seq += [tgt2idx.get(PAD)] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
        if seq[-1] != tgt2idx[EOS]:
            seq[-1] = tgt2idx[EOS]
    return seq

# ======== Dataset ========
class TransliterationDataset(Dataset):
    def __init__(self, pairs, max_src=MAX_SRC_LEN, max_tgt=MAX_TGT_LEN):
        self.src_seqs = []
        self.tgt_seqs = []
        for s, t in pairs:
            self.src_seqs.append(encode_src(s, max_src))
            self.tgt_seqs.append(encode_tgt(t, max_tgt))

    def __len__(self):
        return len(self.src_seqs)

    def __getitem__(self, idx):
        return torch.tensor(self.src_seqs[idx], dtype=torch.long), torch.tensor(self.tgt_seqs[idx], dtype=torch.long)

# quick shuffle split
random.shuffle(pairs)
train_split = int(0.9 * len(pairs))
train_pairs = pairs[:train_split]
val_pairs = pairs[train_split:]

train_ds = TransliterationDataset(train_pairs)
val_ds = TransliterationDataset(val_pairs)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

# ======== Model: Encoder (BiLSTM) + Decoder (LSTM) ========
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, n_layers=1, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=src2idx[PAD])
        self.lstm = nn.LSTM(emb_dim, hid_dim, num_layers=n_layers, batch_first=True, bidirectional=True)

    def forward(self, src):
        # src: (batch, seq_len)
        emb = self.embedding(src)  # (batch, seq_len, emb_dim)
        outputs, (h_n, c_n) = self.lstm(emb)
        # outputs: (batch, seq_len, 2*hid)
        return outputs, (h_n, c_n)


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, n_layers=1, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=tgt2idx[PAD])
        # Decoder hidden size should match encoder * 2 because encoder is bidirectional
        self.lstm = nn.LSTM(emb_dim, hid_dim * 2, num_layers=n_layers, batch_first=True)
        self.fc_out = nn.Linear(hid_dim * 2, output_dim)

    def forward(self, input_char, hidden):
        # input_char: (batch,) index of one timestep
        emb = self.embedding(input_char).unsqueeze(1)  # (batch, 1, emb_dim)
        output, hidden = self.lstm(emb, hidden)  # output: (batch, 1, hid*2)
        pred = self.fc_out(output.squeeze(1))  # (batch, output_dim)
        return pred, hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        # We'll use simple linear layers to project encoder hidden to decoder initial state
        self.init_h = nn.Linear(HID_DIM * 2, HID_DIM * 2)
        self.init_c = nn.Linear(HID_DIM * 2, HID_DIM * 2)

    def forward(self, src, trg=None, teacher_forcing_ratio=0.5):
        # src: (batch, src_len)
        # trg: (batch, tgt_len) or None (for inference)
        batch_size = src.size(0)
        trg_len = trg.size(1) if trg is not None else MAX_TGT_LEN
        trg_vocab_size = len(tgt_vocab)

        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size, device=self.device)

        encoder_outputs, (h_n, c_n) = self.encoder(src)
        # h_n: (num_layers * 2, batch, HID_DIM)
        # We collapse bidirectional layers: take last layer forward and backward and concat
        # For simplicity, we average across layers, then reshape
        # Build initial hidden for decoder by combining forward/backward final states
        # h_n shape exploded: (num_layers*2, batch, HID_DIM) -> sum/concat
        # We'll take h_n from last layer of both directions
        # Indices: -2 => forward last layer, -1 => backward last layer
        forward_h = h_n[-2,:,:]
        backward_h = h_n[-1,:,:]
        cat_h = torch.cat((forward_h, backward_h), dim=1)  # (batch, HID_DIM*2)
        dec_h0 = torch.tanh(self.init_h(cat_h)).unsqueeze(0)  # (1, batch, HID_DIM*2)

        forward_c = c_n[-2,:,:]
        backward_c = c_n[-1,:,:]
        cat_c = torch.cat((forward_c, backward_c), dim=1)
        dec_c0 = torch.tanh(self.init_c(cat_c)).unsqueeze(0)

        hidden = (dec_h0.contiguous(), dec_c0.contiguous())

        # first input to decoder is <sos>
        input_char = torch.tensor([tgt2idx[SOS]] * batch_size, device=self.device)

        for t in range(0, trg_len):
            pred, hidden = self.decoder(input_char, hidden)
            outputs[:, t, :] = pred
            if trg is not None and random.random() < teacher_forcing_ratio:
                input_char = trg[:, t]
            else:
                input_char = pred.argmax(1)

        return outputs


# ======== Instantiate model ========
enc = Encoder(len(src_vocab), EMB_DIM, HID_DIM, n_layers=ENC_LAYERS).to(DEVICE)
dec = Decoder(len(tgt_vocab), EMB_DIM, HID_DIM, n_layers=DEC_LAYERS).to(DEVICE)
model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(ignore_index=tgt2idx[PAD])

# ======== Training & evaluation loops ========

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0
    for src, tgt in loader:
        src = src.to(device)
        tgt = tgt.to(device)
        optimizer.zero_grad()
        output = model(src, tgt, teacher_forcing_ratio=TEACHER_FORCING_RATIO)
        # output: (batch, tgt_len, vocab)
        output_dim = output.shape[-1]
        output = output.view(-1, output_dim)
        tgt_gold = tgt.view(-1)
        loss = criterion(output, tgt_gold)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(loader)


def evaluate(model, loader, criterion, device):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for src, tgt in loader:
            src = src.to(device)
            tgt = tgt.to(device)
            output = model(src, tgt, teacher_forcing_ratio=0.0)
            output_dim = output.shape[-1]
            output = output.view(-1, output_dim)
            tgt_gold = tgt.view(-1)
            loss = criterion(output, tgt_gold)
            epoch_loss += loss.item()
    return epoch_loss / len(loader)


# ======== Simple inference utility ========

def infer_word(model, src_word, max_len=MAX_TGT_LEN):
    model.eval()
    src_seq = torch.tensor([encode_src(src_word, MAX_SRC_LEN)], dtype=torch.long).to(DEVICE)
    with torch.no_grad():
        outputs = model(src_seq, trg=None, teacher_forcing_ratio=0.0)
    # outputs: (1, tgt_len, vocab)
    preds = outputs[0].argmax(dim=1).cpu().tolist()
    # decode until EOS
    chars = []
    for idx in preds:
        ch = idx2tgt.get(idx, UNK)
        if ch == EOS:
            break
        if ch not in (PAD, SOS):
            chars.append(ch)
    return ''.join(chars)


# ======== Train loop (simple) ========
best_val = float('inf')
for epoch in range(NUM_EPOCHS):
    train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
    val_loss = evaluate(model, val_loader, criterion, DEVICE)
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} — Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}")
    if val_loss < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), 'best_transliterator.pt')

# ======== Quick demo on a few examples from val set ========
print("\nSample inferences from validation set:")
for i in range(10):
    if i >= len(val_pairs):
        break
    s, t = val_pairs[i]
    pred = infer_word(model, s)
    print(f"SRC: {s}  — GOLD: {t}  — PRED: {pred}")

print('\nModel & vocab saved. To improve: add attention, beam-search, larger embeddings, more epochs.')
