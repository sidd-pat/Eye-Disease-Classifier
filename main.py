# Suppress TensorFlow / oneDNN noise before ANY imports
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("absl").setLevel(logging.ERROR)
logging.getLogger("watchfiles").setLevel(logging.ERROR)

import io
import time
import datetime
import logging as _logging

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich import box
from rich.logging import RichHandler

console = Console(width=62)

def _setup_rich_logging():
    rich_handler = RichHandler(
        console=console, show_time=True, show_path=False,
        markup=True, rich_tracebacks=False, log_time_format="[%H:%M:%S]",
    )
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        log = _logging.getLogger(name)
        log.handlers.clear()
        log.addHandler(rich_handler)
        log.propagate = False

_setup_rich_logging()

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import tensorflow as tf
from PIL import Image
import numpy as np
import uvicorn

# ─────────────────────────────────────────────
# CONFIGURATION — edit these to match your model
# ─────────────────────────────────────────────
MODEL_PATH  = "model.h5"
IMAGE_SIZE  = (256, 256)
CLASS_NAMES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]  # ← your class names
# ─────────────────────────────────────────────

def print_banner():
    console.print()
    console.print(Panel.fit(
        "[bold green]CNN Image Classifier[/bold green]\n"
        "[dim]FastAPI · TensorFlow · Local Inference[/dim]",
        border_style="green", padding=(0, 4),
    ))
    console.print()

def load_model_from_path():
    console.print(f"[yellow]⏳ Loading model[/yellow] [dim]{MODEL_PATH}[/dim]")
    t0 = time.time()
    try:
        m = tf.keras.models.load_model(MODEL_PATH, compile=False)
        elapsed = time.time() - t0
        t = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
        t.add_column(style="dim")
        t.add_column(style="cyan")
        t.add_row("Model",        MODEL_PATH)
        t.add_row("Input shape",  str(m.input_shape))
        t.add_row("Output shape", str(m.output_shape))
        t.add_row("Classes",      str(len(CLASS_NAMES)))
        t.add_row("Load time",    f"{elapsed:.1f}s")
        console.print(Panel(
            t, title="[bold green]✅  Model Ready[/bold green]",
            border_style="green", padding=(0, 1),
        ))
        console.print()
        return m
    except Exception as e:
        console.print(Panel(
            f"[red]{e}[/red]",
            title="[bold red]❌  Failed to Load Model[/bold red]",
            border_style="red",
        ))
        raise

# ── FastAPI app ───────────────────────────────────────────
app = FastAPI(title="CNN Image Classifier", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

model = None          # loaded in startup, not at import time
_request_count = 0

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMAGE_SIZE)
    arr = np.array(img, dtype=np.float32)  # no normalization — model trained on raw 0-255 pixels
    return np.expand_dims(arr, axis=0)

@app.on_event("startup")
async def on_startup():
    global model
    print_banner()
    model = load_model_from_path()
    console.print(Rule("[bold green]Server Running[/bold green]", style="green"))
    console.print("  [bold]→[/bold] [cyan]http://localhost:8000[/cyan]")
    console.print("  [dim]CTRL+C to stop[/dim]")
    console.print()

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    global _request_count
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    size_kb = len(contents) / 1024

    try:
        input_arr = preprocess_image(contents)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not process image: {e}")

    t0 = time.time()
    preds = model.predict(input_arr, verbose=0)[0]
    infer_ms = (time.time() - t0) * 1000

    top_idx    = int(np.argmax(preds))
    top_class  = CLASS_NAMES[top_idx] if top_idx < len(CLASS_NAMES) else f"class_{top_idx}"
    confidence = float(preds[top_idx])

    top3_idx = np.argsort(preds)[::-1][:3]
    top3 = [
        {"class": CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}",
         "confidence": round(float(preds[i]) * 100, 2)}
        for i in top3_idx
    ]

    _request_count += 1
    now = datetime.datetime.now().strftime("%H:%M:%S")
    bar_width = 16
    filled = int(bar_width * confidence)
    bar = "[green]" + "█" * filled + "[/green][dim]" + "░" * (bar_width - filled) + "[/dim]"

    t = Table(box=box.SIMPLE, show_header=False, padding=(0, 1), expand=False)
    t.add_column(style="dim", min_width=12)
    t.add_column()
    t.add_row("File",       f"[cyan]{file.filename}[/cyan] [dim]({size_kb:.1f} KB)[/dim]")
    t.add_row("Prediction", f"[bold white]{top_class}[/bold white]")
    t.add_row("Confidence", f"{bar} [bold green]{confidence*100:.1f}%[/bold green]")
    t.add_row("Inference",  f"[yellow]{infer_ms:.0f} ms[/yellow]")
    t.add_row("Request #",  f"[dim]{_request_count}[/dim]")
    console.print(Panel(
        t, title=f"[bold cyan]🔍 [{now}][/bold cyan]",
        border_style="cyan", padding=(0, 1),
    ))

    return {"prediction": top_class, "confidence": round(confidence * 100, 2), "top3": top3}

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "classes": CLASS_NAMES}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, log_config=None)
