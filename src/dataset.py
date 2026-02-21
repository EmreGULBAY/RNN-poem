import torch
import random
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from src.config import (SEED, DATA_PATH, POEM_COLUMN, SEQ_LENGTH,
                         STRIDE, BATCH_SIZE, TRAIN_SPLIT)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def load_and_clean_text(path, column):
    print(f"[1/5] Loading dataset from '{path}'...")
    df = pd.read_csv(path)
    print(f"      Found {len(df)} rows.")
    df = df.dropna(subset=[column])
    print(f"      After dropping NaN: {len(df)} poems.")
    poems = df[column].tolist()
    poems = poems[:5000]
    full_text = "\n\n".join(poems)
    full_text = full_text.lower()
    print(f"      Total characters in corpus: {len(full_text):,}")
    return full_text

def build_vocab(text):
    print("[2/5] Building vocabulary...")
    chars = sorted(list(set(text)))
    char2idx = {ch: idx for idx, ch in enumerate(chars)}
    idx2char = {idx: ch for ch, idx in char2idx.items()}
    print(f"      Vocab size: {len(chars)} unique characters.")
    return chars, char2idx, idx2char

def create_sequences(text, char2idx):
    print("[3/5] Creating sequences")
    encoded = [char2idx[ch] for ch in text]
    inputs, targets = [], []
    total = (len(encoded) - SEQ_LENGTH) // STRIDE
    for i in range(0, len(encoded) - SEQ_LENGTH, STRIDE):
        inputs.append(encoded[i: i + SEQ_LENGTH])
        targets.append(encoded[i + 1: i + SEQ_LENGTH + 1])
        if (i // STRIDE) % 500_000 == 0 and i > 0:
            done = i // STRIDE
            print(f"      Progress: {done:,} / {total:,} sequences created...")
    print(f"      Done. Total sequences: {len(inputs):,}")
    return np.array(inputs), np.array(targets)

def split_data(inputs, targets):
    print("[4/5] Splitting into train/val sets...")
    split = int(len(inputs) * TRAIN_SPLIT)
    print(f"      Train samples: {split:,} | Val samples: {len(inputs) - split:,}")
    return inputs[:split], targets[:split], inputs[split:], targets[split:]

class PoemDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = torch.tensor(inputs, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

def get_dataloaders(path=DATA_PATH, column=POEM_COLUMN):
    text = load_and_clean_text(path, column)
    chars, char2idx, idx2char = build_vocab(text)
    inputs, targets = create_sequences(text, char2idx)
    x_train, y_train, x_val, y_val = split_data(inputs, targets)

    print("[5/5] Creating DataLoaders...")
    train_loader = DataLoader(PoemDataset(x_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(PoemDataset(x_val, y_val),
                            batch_size=BATCH_SIZE, shuffle=False)
    print("      DataLoaders ready.\n")

    return train_loader, val_loader, chars, char2idx, idx2char