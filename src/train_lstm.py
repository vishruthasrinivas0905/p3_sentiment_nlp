"""
Sentiment classifier v2: BiLSTM over learned word embeddings, built
from scratch in PyTorch (own vocab + tokenizer, no pretrained embeddings).
Compared against the TF-IDF + Logistic Regression baseline in train_tfidf.py.
"""
import json
import re
from collections import Counter

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

torch.manual_seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PAD, UNK = "<pad>", "<unk>"


def tokenize(text: str):
    return re.findall(r"[a-z']+", text.lower())


def build_vocab(texts, min_freq=1):
    counter = Counter(tok for t in texts for tok in tokenize(t))
    vocab = {PAD: 0, UNK: 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(text, vocab):
    return [vocab.get(tok, vocab[UNK]) for tok in tokenize(text)]


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.data = [torch.tensor(encode(t, vocab), dtype=torch.long) for t in texts]
        self.labels = torch.tensor(labels.values, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def collate(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    padded = pad_sequence(seqs, batch_first=True, padding_value=0)
    return padded, lengths, torch.stack(labels)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        # concat final forward + backward hidden states
        h = torch.cat([hidden[-2], hidden[-1]], dim=1)
        h = self.dropout(h)
        return self.fc(h).squeeze(1)


def main(epochs=15, batch_size=32, lr=1e-3):
    df = pd.read_csv("data/sentiment.csv")
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )

    vocab = build_vocab(train_df["text"])
    train_ds = SentimentDataset(train_df["text"], train_df["label"], vocab)
    test_ds = SentimentDataset(test_df["text"], test_df["label"], vocab)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, collate_fn=collate)

    model = BiLSTMClassifier(vocab_size=len(vocab)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, lengths, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg_loss = total_loss / len(train_ds)

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, lengths, y in test_loader:
                x = x.to(DEVICE)
                logits = model(x, lengths)
                preds = (torch.sigmoid(logits) > 0.5).float().cpu()
                all_preds.extend(preds.tolist())
                all_labels.extend(y.tolist())
        acc = accuracy_score(all_labels, all_preds)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "test_acc": round(acc, 4)})
        print(f"Epoch {epoch:2d} | train_loss={avg_loss:.4f} | test_acc={acc:.4f}")

    f1 = f1_score(all_labels, all_preds)
    torch.save({"model_state": model.state_dict(), "vocab": vocab}, "models/bilstm.pt")
    with open("models/lstm_metrics.json", "w") as f:
        json.dump({"history": history, "final_accuracy": round(acc, 4), "final_f1": round(f1, 4)}, f, indent=2)
    print(f"\nFinal test accuracy: {acc:.4f} | F1: {f1:.4f}")


if __name__ == "__main__":
    main()
