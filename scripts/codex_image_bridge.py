#!/usr/bin/env python3
"""Hermes Codex image bridge for CS Board (stdlib only).

Reads the openai-codex OAuth credential from ~/.hermes/auth.json (same credential pool
Hermes uses for its image_gen provider), calls the ChatGPT/Codex native images endpoints
(`images/generations` / `images/edits`) and writes the PNG to --out.

Usage:
    python3 scripts/codex_image_bridge.py --prompt "..." --out /path/out.png \
        --size 1536x1024 --quality medium [--ref image1.png ...]
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

AUTH_PATH = Path(os.environ.get("HERMES_AUTH_JSON", os.path.expanduser("~/.hermes/auth.json")))
API_MODEL = os.environ.get("CS_BOARD_CODEX_IMAGE_MODEL", "gpt-image-2")


def _load_codex_credential() -> tuple[str, str]:
    data = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
    pool = data.get("credential_pool") or {}
    entries = [e for e in (pool.get("openai-codex") or []) if isinstance(e, dict) and e.get("access_token")]
    if not entries:
        prov = (data.get("providers") or {}).get("openai-codex") or {}
        tok = prov.get("access_token") or prov.get("access")
        if tok:
            return str(tok), "https://chatgpt.com/backend-api/codex"
        raise RuntimeError("no openai-codex credential in Hermes auth.json")
    entries.sort(key=lambda e: (str(e.get("last_status") or "") == "exhausted",))
    for e in entries:
        tok = str(e.get("access_token") or "")
        base = str(e.get("base_url") or "https://chatgpt.com/backend-api/codex")
        if tok:
            return tok, base
    raise RuntimeError("no usable openai-codex access token")


def _codex_headers(token: str) -> dict:
    headers = {
        "User-Agent": "HermesAgent/cs-board-bridge",
        "originator": "hermes-agent",
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "x-codex-image-turn-id": str(uuid.uuid4()),
    }
    try:
        parts = token.split(".")
        if len(parts) >= 2:
            payload = parts[1] + "=" * (-len(parts[1]) % 4)
            auth = json.loads(base64.urlsafe_b64decode(payload)).get("https://api.openai.com/auth", {})
            acct = auth.get("chatgpt_account_id")
            if isinstance(acct, str) and acct:
                headers["ChatGPT-Account-ID"] = acct
            residency = auth.get("chatgpt_data_residency") or auth.get("chatgpt_compute_residency")
            if isinstance(residency, str) and residency.strip():
                headers["x-openai-internal-codex-residency"] = residency.strip()
    except Exception:
        pass
    return headers


def _file_to_data_url(path: str) -> str:
    p = Path(os.path.expanduser(path))
    raw = p.read_bytes()
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    if mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1536x1024")
    ap.add_argument("--quality", default="medium")
    ap.add_argument("--ref", action="append", default=[])
    args = ap.parse_args()

    token, base_url = _load_codex_credential()
    base_url = base_url.strip().rstrip("/")
    headers = _codex_headers(token)
    body: dict = {
        "prompt": args.prompt,
        "model": API_MODEL,
        "n": 1,
        "quality": args.quality if args.quality in {"low", "medium", "high", "xhigh", "max", "auto"} else "medium",
        "size": args.size,
        "background": "opaque",
    }
    if args.ref:
        body["images"] = [{"image_url": _file_to_data_url(r)} for r in args.ref]
        path = "images/edits"
    else:
        path = "images/generations"
    req = urllib.request.Request(
        f"{base_url}/{path}", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        print(f"codex image API HTTP {exc.code}: {exc.read()[:500]!r}", file=sys.stderr)
        return 1
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        print(f"codex image API returned non-JSON: {exc}: {raw[:200]!r}", file=sys.stderr)
        return 1
    data = payload.get("data") if isinstance(payload, dict) else None
    b64 = data[0].get("b64_json") if isinstance(data, list) and data and isinstance(data[0], dict) else None
    if not isinstance(b64, str) or not b64:
        print("codex image API returned no b64_json", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(b64))
    print(json.dumps({"ok": True, "out": str(out), "size": payload.get("size"),
                      "quality": payload.get("quality")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
