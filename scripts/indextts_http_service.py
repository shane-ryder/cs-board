#!/usr/bin/env python3
"""Minimal IndexTTS 2.5 HTTP service (CS Board "fastapi" TTS mode).

Endpoints:
    GET  /api/health   -> {"status": "ok"}
    POST /api/tts      -> multipart form: text, voice (wav file), optional emo/decoding fields
                          returns audio/wav bytes

Run with the IndexTTS torch env (ROCm) instead of the CS Board venv:
    /home/hnz/.venvs/torch314/bin/python scripts/indextts_http_service.py --port 8000

Model: /home/hnz/comfy/models/official/TTS/IndexTTS-2.5  (IndexTTS 2.5, bf16, ROCm)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UPSTREAM = Path(os.environ.get("INDEXTTS_UPSTREAM", "/home/hnz/project/indextts25-upstream"))
MODEL = Path(os.environ.get("INDEXTTS_MODEL", "/home/hnz/comfy/models/official/TTS/IndexTTS-2.5"))
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / ".local-overlay")]

TTS = None
LOCK = threading.Lock()


def load_model() -> None:
    global TTS
    from indextts.infer_v2_5 import IndexTTS2

    t0 = time.time()
    TTS = IndexTTS2(
        cfg_path=str(MODEL / "config.yaml"),
        model_dir=str(MODEL),
        device="cuda:0",
        use_bf16=True,
        use_cuda_kernel=False,
        use_deepspeed=False,
        use_qwen_emo=True,
    )
    print(f"[indextts-http] model loaded in {time.time() - t0:.1f}s", flush=True)


def parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, bytes]]:
    fields: dict[str, str] = {}
    files: dict[str, bytes] = {}
    m = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type or "")
    if not m:
        raise ValueError("missing multipart boundary")
    boundary = (m.group(1) or m.group(2)).strip().encode()
    for part in body.split(b"--" + boundary):
        part = part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        if b"\r\n\r\n" not in part:
            continue
        head, data = part.split(b"\r\n\r\n", 1)
        data = data.rstrip(b"\r\n")
        head_text = head.decode("utf-8", "replace")
        name_m = re.search(r'name="([^"]+)"', head_text)
        if not name_m:
            continue
        name = name_m.group(1)
        if "filename=" in head_text:
            files[name] = data
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


def _float(fields: dict[str, str], key: str, default: float) -> float:
    try:
        return float(fields.get(key, default))
    except (TypeError, ValueError):
        return default


def _int(fields: dict[str, str], key: str, default: int) -> int:
    try:
        return int(float(fields.get(key, default)))
    except (TypeError, ValueError):
        return default


def _bool(fields: dict[str, str], key: str, default: bool) -> bool:
    v = str(fields.get(key, "")).strip().lower()
    if v in ("true", "1", "yes", "on"):
        return True
    if v in ("false", "0", "no", "off"):
        return False
    return default


def synthesize(fields: dict[str, str], files: dict[str, bytes]) -> bytes:
    if TTS is None:
        raise RuntimeError("model not loaded")
    text = (fields.get("text") or "").strip()
    if not text:
        raise ValueError("empty text")
    voice = files.get("voice")
    if not voice:
        raise ValueError("missing voice reference audio")
    lang = "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"
    emo_method = _int(fields, "emo_control_method", 0)
    emo_weight = _float(fields, "emo_weight", 1.0)
    emo_text = (fields.get("emo_text") or "").strip() or None
    use_emo_text = emo_method == 3
    vec = None
    if emo_method == 2:
        raw = [_float(fields, f"vec{i}", 0.0) for i in range(1, 9)]
        try:
            vec = TTS.normalize_emo_vec(raw, apply_bias=True)
        except Exception:
            vec = raw
    top_k = _int(fields, "top_k", 30)
    gen_kwargs = {
        "do_sample": _bool(fields, "do_sample", True),
        "top_p": _float(fields, "top_p", 0.8),
        "top_k": top_k if top_k > 0 else None,
        "temperature": _float(fields, "temperature", 0.8),
        "length_penalty": _float(fields, "length_penalty", 0.0),
        "num_beams": max(1, _int(fields, "num_beams", 3)),
        "repetition_penalty": _float(fields, "repetition_penalty", 10.0),
        "max_mel_tokens": _int(fields, "max_mel_tokens", 1500),
    }
    max_text_tokens = _int(fields, "max_text_tokens_per_segment", 120)
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tf.write(voice)
        voice_path = tf.name
    try:
        t0 = time.time()
        with LOCK:
            result = TTS.infer(
                spk_audio_prompt=voice_path,
                text=text,
                output_path=None,
                lang=lang,
                emo_alpha=emo_weight,
                emo_vector=vec,
                use_emo_text=use_emo_text,
                emo_text=emo_text if use_emo_text else None,
                use_random=False,
                verbose=False,
                max_text_tokens_per_segment=max_text_tokens,
                **gen_kwargs,
            )
        if result is None:
            raise RuntimeError("IndexTTS returned no audio")
        sr, wav = result
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        print(f"[indextts-http] {len(text)} chars -> {sr}Hz in {time.time() - t0:.1f}s", flush=True)
        return buf.getvalue()
    finally:
        try:
            os.unlink(voice_path)
        except OSError:
            pass


class Handler(BaseHTTPRequestHandler):
    server_version = "indextts-http/1.0"

    def log_message(self, fmt, *args):
        print("[indextts-http]", fmt % args, flush=True)

    def _json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/api/health"):
            self._json(200, {"status": "ok", "model": str(MODEL)})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/api/tts"):
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            fields, files = parse_multipart(self.headers.get("Content-Type", ""), body)
            audio = synthesize(fields, files)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(audio)))
            self.end_headers()
            self.wfile.write(audio)
        except Exception as exc:
            print(f"[indextts-http] error: {exc}", flush=True)
            try:
                self._json(500, {"error": str(exc)})
            except Exception:
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    load_model()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[indextts-http] listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
