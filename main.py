import os
from io import BytesIO

import torch
from fastapi import FastAPI, Header, HTTPException, UploadFile
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

API_KEY = os.environ["API_KEY"]
MODEL_NAME = "openai/clip-vit-base-patch32"

app = FastAPI()
processor = CLIPProcessor.from_pretrained(MODEL_NAME)
model = CLIPModel.from_pretrained(MODEL_NAME).eval()


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/embed")
async def embed(file: UploadFile, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        img = Image.open(BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")

    inputs = processor(images=img, return_tensors="pt")
    with torch.inference_mode():
        out = model.get_image_features(**inputs)
        vec = getattr(out, "image_embeds", out)
        vec = vec / vec.norm(p=2, dim=-1, keepdim=True)

    return {"embedding": vec[0].tolist()}