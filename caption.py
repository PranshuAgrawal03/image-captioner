"""Caption one image. Usage: python caption.py photo.jpg"""
import sys
import torch
from PIL import Image
from model import Encoder, Decoder, TRANSFORM, beam_search


class Captioner:
    def __init__(self, path="artifacts/attention.pt"):
        ckpt = torch.load(path, map_location="cpu")
        self.words = ckpt["words"]
        self.decoder = Decoder(len(self.words), ckpt["type"] == "attention")
        self.decoder.load_state_dict(ckpt["state"])
        self.decoder.eval()
        self.encoder = Encoder()

    def __call__(self, image):
        x = TRANSFORM(image.convert("RGB")).unsqueeze(0)
        return beam_search(self.decoder, self.encoder(x), self.words)


if __name__ == "__main__":
    print(Captioner()(Image.open(sys.argv[1])))
