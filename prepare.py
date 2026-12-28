"""Step 1: download Flickr8k, then save image features and the vocabulary."""
import urllib.request, zipfile
from collections import Counter
from pathlib import Path
import torch
from PIL import Image
from tqdm import tqdm
from model import Encoder, TRANSFORM, SPECIALS, tokenize

BASE = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
data, art = Path("data"), Path("artifacts")
data.mkdir(exist_ok=True)
art.mkdir(exist_ok=True)

for name in ["Flickr8k_Dataset.zip", "Flickr8k_text.zip"]:
    if not (data / name).exists():
        print("Downloading", name)
        urllib.request.urlretrieve(BASE + name, data / (name + ".part"))
        (data / (name + ".part")).rename(data / name)
    zipfile.ZipFile(data / name).extractall(data)


def find(filename):
    return next(p for p in data.rglob(filename) if "__MACOSX" not in str(p))


captions = {}
for line in find("Flickr8k.token.txt").read_text().splitlines():
    key, text = line.split("\t")
    captions.setdefault(key.split("#")[0], []).append(tokenize(text))

images = {p.name: p for p in data.rglob("*.jpg") if "__MACOSX" not in str(p)}
splits = {}
for split, file in [("train", "trainImages"), ("val", "devImages"), ("test", "testImages")]:
    names = find(f"Flickr_8k.{file}.txt").read_text().split()
    splits[split] = [n for n in names if n in images and n in captions]

# Vocabulary comes from training captions only, so the test set stays unseen
counts = Counter(w for n in splits["train"] for c in captions[n] for w in c)
words = SPECIALS + sorted(w for w, c in counts.items() if c >= 5)

device = "cuda" if torch.cuda.is_available() else "cpu"
encoder = Encoder().to(device)
feats = {}
names = sum(splits.values(), [])
for i in tqdm(range(0, len(names), 64), desc="Reading images"):
    batch = names[i:i + 64]
    x = torch.stack([TRANSFORM(Image.open(images[n]).convert("RGB")) for n in batch])
    for n, f in zip(batch, encoder(x.to(device)).half().cpu()):
        feats[n] = f.clone()

torch.save({"feats": feats, "captions": captions, "splits": splits, "words": words}, art / "data.pt")
print({k: len(v) for k, v in splits.items()}, "vocabulary:", len(words))
