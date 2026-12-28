"""Shared pieces: text cleaning, image encoder, caption decoder, beam search."""
import re
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

PAD, START, END, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<start>", "<end>", "<unk>"]
TRANSFORM = ResNet50_Weights.IMAGENET1K_V2.transforms()


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


class Encoder(nn.Module):
    """Pretrained ResNet-50 (frozen). Turns an image into 49 regions x 2048 numbers."""
    def __init__(self):
        super().__init__()
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.body = nn.Sequential(*list(net.children())[:-2])
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        return self.body(x).flatten(2).transpose(1, 2)


class Decoder(nn.Module):
    """LSTM that writes a caption. attention=False is the baseline."""
    def __init__(self, vocab_size, attention=True, dim=512):
        super().__init__()
        self.attention = attention
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.init_h = nn.Linear(2048, dim)
        self.init_c = nn.Linear(2048, dim)
        self.att_img = nn.Linear(2048, dim)
        self.att_hid = nn.Linear(dim, dim)
        self.att_score = nn.Linear(dim, 1)
        self.cell = nn.LSTMCell(dim + 2048, dim)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(dim, vocab_size)

    def start_state(self, feats):
        mean = feats.mean(1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def step(self, word, feats, state):
        if self.attention:  # look at different image regions for each word
            energy = torch.tanh(self.att_img(feats) + self.att_hid(state[0]).unsqueeze(1))
            weights = self.att_score(energy).softmax(1)
            context = (weights * feats).sum(1)
        else:
            context = feats.mean(1)
        h, c = self.cell(torch.cat([self.embed(word), context], 1), state)
        return self.out(self.drop(h)), (h, c)

    def forward(self, feats, captions):
        state, outputs = self.start_state(feats), []
        for t in range(captions.size(1) - 1):
            logits, state = self.step(captions[:, t], feats, state)
            outputs.append(logits)
        return torch.stack(outputs, 1)


@torch.no_grad()
def beam_search(decoder, feats, words, beam=3, max_len=30):
    """Keep the `beam` best sentences at each step. feats: (1, 49, 2048)."""
    beams = [(0.0, [START], decoder.start_state(feats))]
    for _ in range(max_len):
        candidates = []
        for score, seq, state in beams:
            if seq[-1] == END:
                candidates.append((score, seq, state))
                continue
            word = torch.tensor([seq[-1]], device=feats.device)
            logits, new_state = decoder.step(word, feats, state)
            logp = logits.log_softmax(1)[0]
            logp[[PAD, START, UNK]] = -1e9
            top, idx = logp.topk(beam)
            candidates += [(score + p.item(), seq + [i.item()], new_state) for p, i in zip(top, idx)]
        beams = sorted(candidates, key=lambda b: b[0] / len(b[1]), reverse=True)[:beam]
        if all(b[1][-1] == END for b in beams):
            break
    return " ".join(words[i] for i in beams[0][1] if i not in (START, END))
