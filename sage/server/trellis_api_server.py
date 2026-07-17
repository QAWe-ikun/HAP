"""Small TRELLIS HTTP service implementing the protocol used by SAGE."""

from __future__ import annotations

import argparse
import gc
import io
import os
import random
import tempfile
import threading
import time
import traceback
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS


parser = argparse.ArgumentParser()
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--model", default="microsoft/TRELLIS-text-xlarge")
args = parser.parse_args()

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")

import torch  # noqa: E402
from trellis.pipelines import TrellisTextTo3DPipeline  # noqa: E402
from trellis.utils import postprocessing_utils  # noqa: E402


print(f"Loading TRELLIS pipeline: {args.model}", flush=True)
pipeline = TrellisTextTo3DPipeline.from_pretrained(args.model)
pipeline.cuda()
texture_size = max(256, int(os.getenv("TRELLIS_TEXTURE_SIZE", "512")))
print(f"TRELLIS ready on {torch.cuda.get_device_name(0)}", flush=True)
print(f"TRELLIS texture size: {texture_size}", flush=True)

app = Flask(__name__)
CORS(app)
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
generation_lock = threading.Lock()


@app.get("/health")
def health():
    return jsonify(
        status="healthy",
        gpu_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0),
        model=args.model,
        texture_size=texture_size,
    )


def run_job(job_id: str, prompt: str, seed: int) -> None:
    started = time.time()
    outputs = None
    glb = None
    try:
        # The pipeline is not thread-safe. SAGE may submit several objects at
        # once, so acknowledge them immediately but serialize GPU generation.
        with generation_lock:
            # SAGE exports a textured mesh and does not consume TRELLIS's
            # radiance-field output. Skipping that decoder reduces peak VRAM.
            outputs = pipeline.run(prompt, seed=seed, formats=["mesh", "gaussian"])
            glb = postprocessing_utils.to_glb(
                outputs["gaussian"][0],
                outputs["mesh"][0],
                simplify=0.95,
                texture_size=texture_size,
            )
            with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                glb.export(temp_path)
                payload = temp_path.read_bytes()
            finally:
                temp_path.unlink(missing_ok=True)
        result = {
            "status": "completed",
            "seed": seed,
            "file_content": payload,
            "generation_time": time.time() - started,
        }
        print(f"Job {job_id} completed in {result['generation_time']:.1f}s", flush=True)
    except Exception as exc:
        traceback.print_exc()
        result = {"status": "failed", "seed": seed, "error": repr(exc)}
        print(f"Job {job_id} failed: {exc!r}", flush=True)
    finally:
        # PyTorch otherwise retains large temporary allocations in its CUDA
        # cache. On WSL that cache competes with Windows Isaac Sim for the same
        # physical GPU and can make Vulkan fail with OUT_OF_DEVICE_MEMORY.
        outputs = None
        glb = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with jobs_lock:
        jobs[job_id].update(result)


@app.post("/generate")
def generate():
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("input_text") or "A simple 3D object")
    seed = int(data.get("seed") or random.randint(1, 1_000_000))
    job_id = f"{int(time.time() * 1000)}_{seed}"
    with jobs_lock:
        jobs[job_id] = {
            "status": "processing",
            "prompt": prompt,
            "seed": seed,
            "created_at": time.time(),
        }
    threading.Thread(target=run_job, args=(job_id, prompt, seed), daemon=True).start()
    return jsonify(status="accepted", job_id=job_id), 202


@app.get("/job/<job_id>")
def job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        snapshot = dict(job) if job else None
    if snapshot is None:
        return jsonify(error="Job not found"), 404
    if snapshot["status"] == "failed":
        return jsonify(status="failed", error=snapshot["error"]), 500
    if snapshot["status"] != "completed":
        return jsonify(status=snapshot["status"], job_id=job_id), 202
    return send_file(
        io.BytesIO(snapshot["file_content"]),
        as_attachment=True,
        download_name=f"generated_model_{snapshot['seed']}.glb",
        mimetype="model/gltf-binary",
    )


if __name__ == "__main__":
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
