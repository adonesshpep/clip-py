import hmac
import os
from contextlib import asynccontextmanager
from io import BytesIO

import torch
from fastapi import FastAPI, Header, HTTPException, UploadFile
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

API_KEY = os.environ["API_KEY"].strip()
MODEL_NAME = "openai/clip-vit-base-patch32"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024  # Laravel allows up to 10 MB

# "bf16" (small, fits 512 MB) or "fp32" (exact match with old embeddings, needs more RAM)
DTYPE = torch.float32 if os.getenv("EMBED_DTYPE", "bf16") == "fp32" else torch.bfloat16

torch.set_num_threads(1)
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["processor"] = CLIPImageProcessor.from_pretrained(MODEL_NAME)
    state["model"] = CLIPVisionModelWithProjection.from_pretrained(
        MODEL_NAME,
        dtype=DTYPE,
        low_cpu_mem_usage=True,
    ).eval()
    yield
    state.clear()


app = FastAPI(lifespan=lifespan)


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/embed")
async def embed(file: UploadFile, x_api_key: str = Header(None)):
    received = (x_api_key or "").strip().encode()
    if not hmac.compare_digest(received, API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large")

    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")

    inputs = state["processor"](images=img, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(DTYPE)

    with torch.inference_mode():
        vec = state["model"](pixel_values=pixel_values).image_embeds.float()
        vec = vec / vec.norm(p=2, dim=-1, keepdim=True)

    return {"embedding": vec[0].tolist(), "dim": vec.shape[-1]}