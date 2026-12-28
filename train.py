"""Step 2: train. Usage: python train.py --model baseline|attention"""
import argparse
import mlflow
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import Decoder, PAD, START, END, UNK

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["baseline", "attention"], default="attention")
ap.add_argument("--epochs", type=int, default=25)
args = ap.parse_args()
torch.manual_seed(42)

data = torch.load("artifacts/data.pt")
words = data["words"]
idx = {w: i for i, w in enumerate(words)}


def pairs(split):
    return [(n, torch.tensor([START] + [idx.get(w, UNK) for w in c] + [END]))
            for n in data["splits"][split] for c in data["captions"][n]]


def collate(batch):
    feats = torch.stack([data["feats"][n] for n, _ in batch]).float()
    return feats, pad_sequence([c for _, c in batch], batch_first=True, padding_value=PAD)


train_dl = DataLoader(pairs("train"), 64, shuffle=True, collate_fn=collate)
val_dl = DataLoader(pairs("val"), 64, collate_fn=collate)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Decoder(len(words), args.model == "attention").to(device)
opt = torch.optim.Adam(model.parameters(), lr=4e-4)
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)


def run(loader, train):
    model.train(train)
    total = 0
    for feats, caps in tqdm(loader, leave=False):
        feats, caps = feats.to(device), caps.to(device)
        with torch.set_grad_enabled(train):
            loss = loss_fn(model(feats, caps).flatten(0, 1), caps[:, 1:].flatten())
        if train:
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        total += loss.item()
    return total / len(loader)


best, bad = float("inf"), 0
with mlflow.start_run(run_name=args.model):
    mlflow.log_params(vars(args))
    for epoch in range(args.epochs):
        tr, val = run(train_dl, True), run(val_dl, False)
        mlflow.log_metrics({"train_loss": tr, "val_loss": val}, step=epoch)
        print(f"epoch {epoch + 1}: train {tr:.3f}  val {val:.3f}")
        if val < best:
            best, bad = val, 0
            torch.save({"state": model.state_dict(), "words": words, "type": args.model},
                       f"artifacts/{args.model}.pt")
        else:
            bad += 1
            if bad == 3:  # early stopping
                break
