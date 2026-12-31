import sys, urllib.request
from pathlib import Path
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from caption import Captioner

URL = "https://github.com/PranshuAgrawal03/image-captioner/releases/download/v1.0/attention.pt"

@st.cache_resource
def load():
    path = ROOT / "attention.pt"
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    return Captioner(path)

st.title("Image Caption Generator")
file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
if file:
    image = Image.open(file).convert("RGB")
    st.image(image)
    st.success(load()(image))
