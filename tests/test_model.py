import torch
from model import Decoder, beam_search, tokenize


def test_tokenize_keeps_one_letter_words():
    assert tokenize("A dog, a t-shirt!") == ["a", "dog", "a", "t", "shirt"]


def test_decoder_shapes():
    for attention in (True, False):
        out = Decoder(20, attention)(torch.randn(2, 49, 2048), torch.ones(2, 5).long())
        assert out.shape == (2, 4, 20)


def test_beam_search_returns_text():
    words = [str(i) for i in range(20)]
    model = Decoder(20).eval()
    assert isinstance(beam_search(model, torch.randn(1, 49, 2048), words, max_len=5), str)
