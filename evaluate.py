"""Step 3: score on the test set. Usage: python evaluate.py --model attention --beam 3"""
import argparse
import nltk
import torch
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.cider.cider import Cider
from tqdm import tqdm
from model import Decoder, beam_search

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["baseline", "attention"], default="attention")
ap.add_argument("--beam", type=int, default=3)
args = ap.parse_args()
nltk.download("wordnet", quiet=True)

data = torch.load("artifacts/data.pt")
ckpt = torch.load(f"artifacts/{args.model}.pt", map_location="cpu")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Decoder(len(ckpt["words"]), args.model == "attention").to(device)
model.load_state_dict(ckpt["state"])
model.eval()

refs, hyps = {}, {}
for n in tqdm(data["splits"]["test"]):
    feats = data["feats"][n].float().unsqueeze(0).to(device)
    hyps[n] = [beam_search(model, feats, ckpt["words"], args.beam)]
    refs[n] = [" ".join(c) for c in data["captions"][n]]

split_refs = [[r.split() for r in refs[n]] for n in refs]
bleu = corpus_bleu(split_refs, [hyps[n][0].split() for n in refs])
meteor = sum(meteor_score(r, hyps[n][0].split()) for r, n in zip(split_refs, refs)) / len(refs)
cider = Cider().compute_score(refs, hyps)[0]
row = f"{args.model},beam={args.beam},BLEU-4={bleu:.3f},METEOR={meteor:.3f},CIDEr={cider:.3f}"
print(row)
with open("results.csv", "a") as f:
    f.write(row + "\n")
