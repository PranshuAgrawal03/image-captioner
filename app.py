"""Web demo. Run: uvicorn app:app"""
import html, io
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image
from caption import Captioner

app = FastAPI()
captioner = Captioner()
FORM = """<h2>Image Caption Generator</h2>
<form action="/caption" method="post" enctype="multipart/form-data">
<input type="file" name="file" accept="image/*" required> <button>Describe</button></form>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return FORM


@app.post("/caption", response_class=HTMLResponse)
def caption(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Please upload a valid image")
    return FORM + f"<p><b>Caption:</b> {html.escape(captioner(image))}</p>"
