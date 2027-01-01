"""英文时政视频工作流（半自动 / 自动）。

六个步骤：选题与调研 → 脚本与开头钩子 → 素材准备 → 分镜与白板编排 → 渲染与质检 → 包装与发布。
状态和产物都写在 .webapp/workflows/<id>/ 下，前端页面 /workflow 读取并展示。
人工关口：选题选择、脚本确认、素材勾选、质检通过、包装确认；auto 模式下会自动推进到下一个关口。
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import wave
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = Path(os.environ.get("CS_BOARD_STATE_DIR", str(ROOT / ".webapp"))).expanduser().resolve()
WORKFLOW_DIR = STATE_DIR / "workflows"
JOBS_DIR = STATE_DIR / "jobs"
API_BASE = os.environ.get("CS_BOARD_API_BASE", "http://127.0.0.1:18765")

STEP_KEYS = ["topic", "script", "materials", "storyboard", "render", "package"]
STEP_LABELS = {
    "topic": "1 选题与调研",
    "script": "2 脚本与开头钩子",
    "materials": "3 素材准备",
    "storyboard": "4 分镜与白板编排",
    "render": "5 渲染与质检",
    "package": "6 包装与发布",
}

router = APIRouter()
_LOCK = threading.Lock()
_ACTIVE: set[str] = set()


# ---------------------------------------------------------------- storage

def _now() -> float:
    return time.time()


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


def _wf_dir(wid: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{8}", wid or ""):
        raise HTTPException(404, "工作流不存在")
    return WORKFLOW_DIR / wid


def _wf_path(wid: str) -> Path:
    return _wf_dir(wid) / "workflow.json"


def _load(wid: str) -> dict[str, Any]:
    path = _wf_path(wid)
    if not path.is_file():
        raise HTTPException(404, "工作流不存在")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(500, f"工作流数据损坏：{exc}") from exc


def _save(wf: dict[str, Any]) -> None:
    wf["updated_at"] = _now()
    path = _wf_path(wf["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(wf, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _update(wid: str, fn: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    with _LOCK:
        wf = _load(wid)
        fn(wf)
        _save(wf)
        return wf


def _log(wf: dict[str, Any], step: str, message: str) -> None:
    entry = wf["steps"][step]
    entry.setdefault("log", []).append(f"{datetime.now().strftime('%H:%M:%S')} {message}")
    entry["log"] = entry["log"][-80:]
    entry["updated_at"] = _now()


def _set_step(wid: str, step: str, status: str, message: str = "", log: str | None = None) -> dict[str, Any]:
    def fn(wf: dict[str, Any]) -> None:
        entry = wf["steps"][step]
        entry["status"] = status
        entry["message"] = message
        entry["updated_at"] = _now()
        if log:
            _log(wf, step, log)
    return _update(wid, fn)


def _summary(wf: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": wf["id"],
        "title": wf.get("title") or wf.get("seed", "")[:40] or "未命名工作流",
        "seed": wf.get("seed", ""),
        "mode": wf.get("mode", "manual"),
        "created_at": wf.get("created_at"),
        "updated_at": wf.get("updated_at"),
        "done": bool(wf.get("done")),
        "steps": {k: wf["steps"][k].get("status", "pending") for k in STEP_KEYS},
    }


# ---------------------------------------------------------------- LLM / JSON

def _llm(prompt: str, timeout: float = 1200) -> str:
    from . import server as srv
    config = srv.load_config()
    payload = srv.provider_post(config, "responses", {"model": config["text_model"], "input": prompt}, timeout=timeout)
    return str(srv.extract_response_text(payload) or "").strip()


def _parse_json(text: str) -> Any:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    idxs = [i for i in (text.find("["), text.find("{")) if i >= 0]
    if not idxs:
        raise ValueError("模型没有返回 JSON")
    start = min(idxs)
    end = max(text.rfind("]"), text.rfind("}"))
    if end <= start:
        raise ValueError("模型返回的 JSON 不完整")
    return json.loads(text[start : end + 1])


def _llm_json(prompt: str) -> Any:
    text = _llm(prompt)
    try:
        return _parse_json(text)
    except (ValueError, json.JSONDecodeError):
        text = _llm(prompt + "\n\nIMPORTANT: Output ONLY valid JSON, no markdown fences, no notes.")
        return _parse_json(text)


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _news_query(seed: str) -> str:
    """Short Google News query derived from a long editor seed."""
    text = re.split(r"\s*[—–]\s*|\s+\(|\s+-\s+", str(seed or ""))[0]
    text = re.sub(r"\b(why|how|what|when|where|which|who|the|a|an|is|are|does|do|matters?|explained?|explain|timely|english|current[- ]affairs|whiteboard|explainer|video)\b", " ", text, flags=re.I)
    words = re.findall(r"[A-Za-z0-9']+", text)
    return " ".join(words[:7])


def _news_headlines(query: str, limit: int = 6) -> list[dict[str, str]]:
    """Recent headlines via Google News RSS (timely context only; never copy text)."""
    from urllib.parse import quote_plus
    q = str(query or "").strip()
    if not q or q.startswith("(no specific"):
        q = "top world news"
    url = f"https://news.google.com/rss/search?q={quote_plus(q + ' when:14d')}&hl=en-US&gl=US&ceid=US:en"
    try:
        r = httpx.get(url, headers={"User-Agent": "Mozilla/5.0 EnglishWhiteboardWorkflow/1.0"}, timeout=25)
        r.raise_for_status()
        root = ET.fromstring(r.content)
    except Exception:  # noqa: BLE001
        return []
    out: list[dict[str, str]] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        src_el = item.find("source")
        src = (src_el.text or "").strip() if src_el is not None else ""
        pub = (item.findtext("pubDate") or "").strip()
        out.append({"title": title, "source": src, "date": pub[:16], "link": (item.findtext("link") or "").strip()})
        if len(out) >= limit:
            break
    words = q.split()
    if not out and len(words) > 3:
        shorter = quote_plus(" ".join(words[:3]) + " when:30d")
        try:
            r2 = httpx.get(f"https://news.google.com/rss/search?q={shorter}&hl=en-US&gl=US&ceid=US:en",
                           headers={"User-Agent": "Mozilla/5.0 EnglishWhiteboardWorkflow/1.0"}, timeout=25)
            r2.raise_for_status()
            root2 = ET.fromstring(r2.content)
            for item in root2.iter("item"):
                title = (item.findtext("title") or "").strip()
                if not title:
                    continue
                src_el = item.find("source")
                out.append({"title": title, "source": (src_el.text or "").strip() if src_el is not None else "",
                            "date": (item.findtext("pubDate") or "").strip()[:16],
                            "link": (item.findtext("link") or "").strip()})
                if len(out) >= limit:
                    break
        except Exception:  # noqa: BLE001
            pass
    return out


def _news_block_for(heads: list[dict[str, str]]) -> str:
    if not heads:
        return "(no fresh headlines available — do not fabricate a specific date; use a clear recent timeframe or well-known facts only)"
    lines = ["Recent headlines (Google News RSS, past 14 days; use only as timely context, rewrite in your own words, never copy verbatim):"]
    for h in heads:
        lines.append(f"- {h.get('title','')} ({h.get('source','')}, {h.get('date','')})")
    return "\n".join(lines)


TOPIC_PROMPT = """You are the story editor for an English-language YouTube whiteboard-explainer channel about geopolitics, economics and history (8-12 minute videos, calm factual explainer narration, no face camera).
Today is {today}.
Editor's direction: {seed}
{reference_block}
{news_block}

Propose 4 distinct video topics. Prefer a current news peg tied to an evergreen question people actually search. Ground them in well-known facts; never invent statistics.
Return ONLY a JSON array of 4 objects, each with exactly these keys:
- "title": English working title, under 60 characters, natural and curiosity-driven, primary search keyword up front
- "hook": English opening hook (1-2 sentences, starts directly inside the story, no channel greeting)
- "news_peg": REQUIRED whenever a supplied headline is relevant: 1-2 English sentences naming the concrete recent real-world event (who / what / when, with a date or clear recent timeframe) that makes this topic timely right now, anchored on that headline; never invent dates, numbers or quotes; "" only if none of the supplied headlines relates to the topic
- "news_sources": array of 0-2 headline titles/sources from the list below backing the news peg (empty array if none)
- "summary_zh": 1-2 Chinese sentences explaining the angle and why viewers would click
- "search_keyword": the main phrase viewers would type into YouTube or Google
- "risk": short Chinese note on copyright / fact-check / sensitivity risk, or "低"
"""

SCRIPT_PROMPT = """You are writing the narration script for an English YouTube whiteboard explainer video (channel style: calm, clear, factual; no channel intro; the video opens directly inside the story).
Topic: {title}
Angle: {summary_zh}
Suggested hook: {hook}
News context for the opening:
{news_block}

Write a 1200-1700 word narration for an 8-11 minute video, in plain spoken English (short sentences, contractions fine, explain jargon in a few words).
Return ONLY a JSON object with exactly these keys:
"hooks": array of 3 alternative opening hooks (1-2 sentences each, English); the strongest one should also open your script and lead into the news peg;
"paragraphs": array of 8-14 objects, each {{"text": "narration paragraph in English, 80-160 words", "whiteboard": "short English note: what the whiteboard illustration for this beat shows", "material": "empty string, OR a concrete material need for this beat. At most 4 non-empty material needs in the whole script, and include at least 1 real photo need ('photo: ...', e.g. 'photo: satellite image of the Strait of Hormuz' / 'photo: commercial oil tanker') and at least 1 reaction meme at a key or punchline beat ('reaction meme: <short reaction description>', e.g. 'reaction meme: shocked traders' / 'reaction meme: pain at the gas pump')."}};
"sources": array of 2-4 source or fact-check pointers (English);
"title": final working title (English, under 60 characters).

Rules:
- The "text" paragraphs must read continuously when joined (no headings, no bullets, no stage directions inside text).
- Opening: NO self-introduction, NO channel greeting, NO "Hi/Hello everyone" or "I'm Kai" line — the first paragraph starts immediately with the story hook and a brief factual news peg (2-3 sentences): the concrete recent event (who/what/when, with date or clear recent timeframe, one grounded detail) from the news context above — then turn from that event into the bigger question and explain. Never open cold mid-explanation with no factual grounding, and never invent dates, numbers or quotes; if no reliable fresh news is supplied, use a clearly-framed recent timeframe on well-established facts.
- Use only well-established facts. Never invent precise statistics, dates or quotes; when unsure, phrase qualitatively or omit.
- End with a short calm takeaway and a light sign-off that (a) ties the channel brand to the host name and (b) invites viewers to share their own take in the comments, e.g. "That's my take. I'm Kai — what's your take? Leave it in the comments, and see you in the next one." (may vary slightly; keep it 1-2 short sentences, no long outro).
- The first paragraph must be the chosen hook (start inside the story).
"""

PACKAGE_PROMPT = """You are the packaging editor for an English YouTube whiteboard explainer channel.
Video title: {title}
Narration script:
{script}

Return ONLY a JSON object with exactly these keys:
"titles": array of 3 title options (English, under 60 characters, primary search keyword up front, no clickbait lies);
"description": full YouTube description in English (2 short intro lines containing the core keyword, then 2-4 sentences summary, then "Sources:" with the source list where available; no chapter timestamps inside it — they are added separately);
"tags": array of 6-10 tags;
"thumbnail_text": array of 3 short thumbnail text options (2-4 words);
"pinned_comment": 1-2 sentences in English;
"chapters": array of 4-8 objects {{"paragraph": <0-based paragraph index>, "label": "short chapter label"}}; must include paragraph 0.
"""


# ---------------------------------------------------------------- topic step

def _run_topic(wid: str) -> None:
    _set_step(wid, "topic", "running", "正在生成选题候选…", log="开始生成选题候选")
    try:
        wf = _load(wid)
        seed = str(wf.get("seed") or "").strip() or "(no specific direction — editor's pick)"
        ref = wf.get("reference") or {}
        ref_block = ""
        if ref.get("status") == "done" and ref.get("digest"):
            ref_block = ("Reference-video breakdown from rea-video (use its structure, pacing and angle as INSPIRATION for ORIGINAL topics; never copy its titles or script):\n"
                         + str(ref["digest"])[:4000])
        heads = _news_headlines(_news_query(seed) or seed, 6)
        data = _llm_json(TOPIC_PROMPT.format(today=_today(), seed=seed, reference_block=ref_block,
                                             news_block=_news_block_for(heads)))
        if isinstance(data, dict):
            data = data.get("topics") or data.get("items") or []
        if not isinstance(data, list) or not data:
            raise RuntimeError("选题模型没有返回有效列表")
        topics = []
        for item in data[:6]:
            if not isinstance(item, dict):
                continue
            topics.append({
                "title": str(item.get("title") or "").strip()[:120],
                "hook": str(item.get("hook") or "").strip(),
                "news_peg": str(item.get("news_peg") or "").strip(),
                "news_sources": [str(x).strip() for x in (item.get("news_sources") or []) if str(x).strip()][:2],
                "summary_zh": str(item.get("summary_zh") or "").strip(),
                "search_keyword": str(item.get("search_keyword") or "").strip(),
                "risk": str(item.get("risk") or "").strip(),
            })
        topics = [t for t in topics if t["title"]]
        if not topics:
            raise RuntimeError("选题模型返回的候选都缺少标题")

        def fn(w: dict[str, Any]) -> None:
            w["topics"] = topics
            w["topic"] = None
            w["topic_index"] = None
            w["steps"]["topic"].update(status="waiting", message=f"已生成 {len(topics)} 个选题候选，请选择一个", updated_at=_now())
            _log(w, "topic", f"已生成 {len(topics)} 个选题候选，等待选择")
        _update(wid, fn)
    except Exception as exc:  # noqa: BLE001
        _set_step(wid, "topic", "error", f"生成选题失败：{exc}", log=f"失败：{exc}")


def _select_topic(wid: str, index: int) -> dict[str, Any]:
    def fn(wf: dict[str, Any]) -> None:
        topics = wf.get("topics") or []
        if index < 0 or index >= len(topics):
            raise HTTPException(400, "选题序号无效")
        topic = topics[index]
        wf["topic"] = topic
        wf["topic_index"] = index
        if not wf.get("title") or wf.get("title") in ("未命名工作流", ""):
            wf["title"] = topic["title"]
        wf["steps"]["topic"].update(status="done", message="已选定选题", updated_at=_now())
        _log(wf, "topic", f"已选定选题：{topic['title']}")
    return _update(wid, fn)


def _set_topic(wid: str, title: str, hook: str = "") -> dict[str, Any]:
    title = (title or "").strip()
    if not title:
        raise HTTPException(400, "选题标题不能为空")

    def fn(wf: dict[str, Any]) -> None:
        wf["topic"] = {"title": title, "hook": hook.strip(), "news_peg": "", "news_sources": [], "summary_zh": "", "search_keyword": "", "risk": ""}
        wf["topic_index"] = None
        wf["title"] = title
        wf["steps"]["topic"].update(status="done", message="使用自定义选题", updated_at=_now())
        _log(wf, "topic", f"使用自定义选题：{title}")
    return _update(wid, fn)


# ---------------------------------------------------------------- script step

def _script_language_note(wf: dict[str, Any]) -> str:
    return ""


def _run_script(wid: str) -> None:
    _set_step(wid, "script", "running", "正在撰写脚本…", log="开始撰写脚本")
    try:
        wf = _load(wid)
        topic = wf.get("topic")
        if not topic:
            wf["topic"] = {"title": wf.get("title") or wf.get("seed", "")[:80], "hook": "", "summary_zh": ""}
            topic = wf["topic"]
        news_peg = str(topic.get("news_peg") or "").strip()
        news_sources = [str(x) for x in (topic.get("news_sources") or []) if str(x).strip()]
        if news_peg:
            news_block = "Topic news peg (use it to open the script):\n- " + news_peg
            if news_sources:
                news_block += "\nSupporting headline(s): " + "; ".join(news_sources[:2])
        else:
            news_block = _news_block_for(_news_headlines(_news_query(str(topic.get("title") or "")) or str(topic.get("title") or ""), 5))
        prompt = SCRIPT_PROMPT.format(
            title=topic.get("title", ""),
            summary_zh=topic.get("summary_zh", ""),
            hook=topic.get("hook", ""),
            news_block=news_block,
        )
        data = _llm_json(prompt)
        if not isinstance(data, dict):
            raise RuntimeError("脚本模型返回结构无效")
        paragraphs_raw = data.get("paragraphs") or []
        paragraphs: list[dict[str, Any]] = []
        for item in paragraphs_raw:
            if not isinstance(item, dict) or not str(item.get("text") or "").strip():
                continue
            paragraphs.append({
                "text": str(item.get("text") or "").strip(),
                "whiteboard": str(item.get("whiteboard") or "").strip(),
                "material": str(item.get("material") or "").strip(),
            })
        if len(paragraphs) < 3:
            raise RuntimeError("脚本段落太少，重试或换选题")
        hooks = [str(h).strip() for h in (data.get("hooks") or []) if str(h).strip()][:3]
        script = {
            "hooks": hooks,
            "paragraphs": paragraphs,
            "sources": [str(s).strip() for s in (data.get("sources") or []) if str(s).strip()][:6],
            "title": str(data.get("title") or topic.get("title", "")).strip(),
        }
        text = "\n\n".join(p["text"] for p in paragraphs)

        def fn(w: dict[str, Any]) -> None:
            w["script"] = script
            w["script_text"] = text
            w["script_approved"] = False
            w["steps"]["script"].update(status="waiting", message=f"脚本已生成（{len(paragraphs)} 段，{len(text.split())} 词），请检查确认", updated_at=_now())
            _log(w, "script", f"脚本已生成：{len(paragraphs)} 段，{len(text.split())} 词")
        _update(wid, fn)
    except Exception as exc:  # noqa: BLE001
        _set_step(wid, "script", "error", f"生成脚本失败：{exc}", log=f"失败：{exc}")


def _save_script_text(wid: str, text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise HTTPException(400, "脚本不能为空")

    def fn(wf: dict[str, Any]) -> None:
        script = wf.get("script") or {"hooks": [], "paragraphs": [], "sources": [], "title": wf.get("title", "")}
        parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        old = script.get("paragraphs") or []
        new_paras = []
        for i, part in enumerate(parts):
            prev = old[i] if i < len(old) else {}
            new_paras.append({"text": part, "whiteboard": prev.get("whiteboard", ""), "material": prev.get("material", "")})
        script["paragraphs"] = new_paras
        wf["script"] = script
        wf["script_text"] = "\n\n".join(parts)
        wf["script_approved"] = False
        wf["steps"]["script"].update(status="waiting", message="脚本已保存修改，请确认", updated_at=_now())
        _log(wf, "script", f"手动保存脚本（{len(parts)} 段）")
    return _update(wid, fn)


def _approve_script(wid: str) -> dict[str, Any]:
    def fn(wf: dict[str, Any]) -> None:
        if not wf.get("script"):
            raise HTTPException(400, "还没有脚本")
        wf["script_approved"] = True
        wf["steps"]["script"].update(status="done", message="脚本已确认", updated_at=_now())
        _log(wf, "script", "用户确认脚本")
    return _update(wid, fn)


# ---------------------------------------------------------------- materials step

def _search_openverse(query: str, limit: int = 3) -> list[dict[str, Any]]:
    headers = {"User-Agent": "EnglishWhiteboardWorkflow/1.0 (local research tool)"}
    r = httpx.get(
        "https://api.openverse.org/v1/images/",
        params={"q": query, "page_size": max(1, min(limit, 5)), "license_type": "commercial"},
        headers=headers,
        timeout=25,
    )
    r.raise_for_status()
    out: list[dict[str, Any]] = []
    for item in (r.json().get("results") or [])[:limit]:
        thumb = str(item.get("thumbnail") or item.get("url") or "")
        if not thumb:
            continue
        lic = " ".join(str(x) for x in (item.get("license"), item.get("license_version")) if x)
        out.append({
            "title": str(item.get("title") or "").strip(),
            "thumb": thumb,
            "descurl": str(item.get("foreign_landing_url") or item.get("url") or ""),
            "license": lic,
            "artist": str(item.get("creator") or "")[:120],
            "origin": "openverse",
        })
    return out


_IMGFLIP_CACHE: dict[str, Any] = {"at": 0.0, "memes": []}


def _imgflip_memes() -> list[dict[str, Any]]:
    now = time.time()
    if _IMGFLIP_CACHE["memes"] and now - float(_IMGFLIP_CACHE["at"]) < 3600:
        return list(_IMGFLIP_CACHE["memes"])
    r = httpx.get("https://api.imgflip.com/get_memes",
                  headers={"User-Agent": "EnglishWhiteboardWorkflow/1.0 (local research tool)"}, timeout=30)
    r.raise_for_status()
    memes = ((r.json().get("data") or {}).get("memes") or [])
    memes = [m for m in memes if m.get("name") and m.get("url")]
    _IMGFLIP_CACHE.update(at=now, memes=memes)
    return list(memes)


def _search_imgflip(need: str, limit: int = 3) -> list[dict[str, Any]]:
    memes = _imgflip_memes()
    if not memes:
        return []
    names = [str(m["name"]) for m in memes]
    picked: list[str] = []
    try:
        prompt = (
            "Choose reaction-meme templates for an English current-affairs whiteboard video beat.\n"
            f"Beat's reaction need: {need}\n"
            "Available imgflip template names:\n" + ", ".join(names) + "\n\n"
            "Pick up to 3 template names that best express this reaction genuinely and read clearly for an international news audience "
            "(prefer well-known, instantly readable memes; no offensive/NSFW picks). "
            'Return ONLY JSON: {"names": ["..."]}'
        )
        data = _llm_json(prompt)
        if isinstance(data, dict):
            cand = data.get("names") or data.get("templates") or []
            if isinstance(cand, str):
                cand = [cand]
            if isinstance(cand, list):
                for name in cand:
                    name = str(name).strip()
                    if name in names and name not in picked:
                        picked.append(name)
    except Exception:  # noqa: BLE001
        picked = []
    if len(picked) < limit:
        tokens = [t for t in re.findall(r"[a-z]+", str(need).lower()) if len(t) > 2]
        scored = []
        for name in names:
            ln = name.lower()
            score = sum(2 if t in ln else 0 for t in tokens)
            if score > 0:
                scored.append((score, name))
        scored.sort(key=lambda x: (-x[0], x[1]))
        for _, name in scored:
            if name not in picked:
                picked.append(name)
            if len(picked) >= limit:
                break
    out: list[dict[str, Any]] = []
    by_name = {str(m["name"]): m for m in memes}
    for name in picked[:limit]:
        m = by_name.get(name)
        if not m:
            continue
        out.append({
            "title": name,
            "thumb": str(m.get("url") or ""),
            "descurl": f"https://imgflip.com/meme/{m.get('id', '')}",
            "license": "imgflip meme template (editorial/commentary use; check underlying rights)",
            "artist": "imgflip",
            "origin": "imgflip",
        })
    return out


def _search_commons(query: str, limit: int = 3) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 640,
    }
    headers = {"User-Agent": "EnglishWhiteboardWorkflow/1.0 (local research tool)"}
    r = httpx.get("https://commons.wikimedia.org/w/api.php", params=params, headers=headers, timeout=45)
    r.raise_for_status()
    pages = (r.json().get("query") or {}).get("pages") or {}
    out: list[dict[str, Any]] = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}

        def meta_val(key: str) -> str:
            raw = str((meta.get(key) or {}).get("value") or "")
            return re.sub(r"<[^>]+>", "", raw).strip()

        out.append({
            "title": str(page.get("title") or "").replace("File:", ""),
            "thumb": info.get("thumburl") or info.get("url") or "",
            "descurl": info.get("descriptionurl") or "",
            "license": meta_val("LicenseShortName"),
            "artist": meta_val("Artist")[:120],
        })
    return [o for o in out if o["thumb"]]


def _run_materials(wid: str) -> None:
    _set_step(wid, "materials", "running", "正在按脚本查找真实素材候选…", log="开始搜索素材候选")
    try:
        wf = _load(wid)
        paragraphs = (wf.get("script") or {}).get("paragraphs") or []
        wf_dir = _wf_dir(wid)
        (wf_dir / "materials").mkdir(parents=True, exist_ok=True)
        candidates: list[dict[str, Any]] = []
        seq = 0
        errors: list[str] = []
        for pi, para in enumerate(paragraphs):
            need = str(para.get("material") or "").strip()
            if not need:
                continue
            meme_match = re.match(r"(?:reaction\s+)?meme\s*[:：]?\s*(.*)", need, flags=re.I)
            is_meme = bool(meme_match)
            query = (meme_match.group(1) if meme_match else need).strip() or need
            query = re.sub(r"[（）()\[\]]", " ", query).strip()
            results: list[dict[str, Any]] = []
            if is_meme:
                try:
                    results = _search_imgflip(need, limit=3)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"第 {pi + 1} 段表情包搜索失败：{str(exc)[:120]}")
                if not results:
                    query = re.sub(r"^(?:reaction\s+)?meme\s*[:：]?\s*", "", query, flags=re.I).strip() or "reaction"
            if not results:
                try:
                    results = _search_openverse(query, limit=3)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"第 {pi + 1} 段 Openverse 搜索失败：{str(exc)[:120]}")
            if not results:
                try:
                    results = _search_commons(query, limit=3)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"第 {pi + 1} 段 Wikimedia 搜索失败：{str(exc)[:120]}")
                    continue
            for res in results:
                seq += 1
                cid = f"m{seq:02d}"
                from urllib.parse import urlparse
                ext = Path(urlparse(str(res.get("thumb") or "")).path).suffix.lower()
                if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                    ext = ".jpg"
                path = wf_dir / "materials" / f"{cid}{ext}"
                try:
                    resp = httpx.get(res["thumb"], headers={"User-Agent": "EnglishWhiteboardWorkflow/1.0 (local research tool)"}, timeout=60, follow_redirects=True)
                    resp.raise_for_status()
                    path.write_bytes(resp.content)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{cid} 下载失败：{exc}")
                    continue
                candidates.append({
                    "id": cid,
                    "para": pi,
                    "need": need,
                    "query": query,
                    "file": f"materials/{cid}{ext}",
                    "title": res.get("title", ""),
                    "source_url": res.get("descurl", ""),
                    "license": res.get("license", ""),
                    "artist": res.get("artist", ""),
                    "selected": False,
                    "origin": res.get("origin", "wikimedia"),
                    "kind": "meme" if (is_meme or res.get("origin") == "imgflip") else "photo",
                })
        with _LOCK:
            w = _load(wid)
            existing_uploads = [c for c in (w.get("materials") or []) if c.get("origin") == "upload"]
            w["materials"] = candidates + existing_uploads
            w["materials_searched"] = True
            w["materials_approved"] = False
            w["steps"]["materials"].update(
                status="waiting",
                message=f"找到 {len(candidates)} 张素材候选，请勾选需要的（可跳过）" if candidates else "没有找到素材候选，可上传自己的图片或直接跳过",
                updated_at=_now(),
            )
            _log(w, "materials", f"素材搜索完成：{len(candidates)} 个候选" + (f"，{len(errors)} 个失败" if errors else ""))
            for err in errors[:12]:
                _log(w, "materials", err)
            _save(w)
    except Exception as exc:  # noqa: BLE001
        _set_step(wid, "materials", "error", f"素材搜索失败：{exc}", log=f"失败：{exc}")


def _select_materials(wid: str, ids: list[str], approved: bool = True) -> dict[str, Any]:
    def fn(wf: dict[str, Any]) -> None:
        id_set = set(ids or [])
        for mat in wf.get("materials") or []:
            mat["selected"] = mat.get("id") in id_set
        if approved:
            wf["materials_approved"] = True
            chosen = sum(1 for m in wf.get("materials") or [] if m.get("selected"))
            wf["steps"]["materials"].update(status="done", message=f"已确认素材（{chosen} 张）", updated_at=_now())
            _log(wf, "materials", f"用户确认素材：{chosen} 张")
        else:
            _log(wf, "materials", "已保存素材勾选")
    return _update(wid, fn)


async def _save_upload(wid: str, upload: UploadFile, para: int, label: str) -> dict[str, Any]:
    wf = _load(wid)
    suffix = Path(upload.filename or "upload.png").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        raise HTTPException(400, "只支持 png / jpg / webp / gif 图片")
    wf_dir = _wf_dir(wid)
    (wf_dir / "materials").mkdir(parents=True, exist_ok=True)
    mid = f"u{uuid.uuid4().hex[:6]}"
    data = await upload.read()
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(400, "图片不能超过 15MB")
    path = wf_dir / "materials" / f"{mid}{suffix}"
    path.write_bytes(data)

    def fn(w: dict[str, Any]) -> None:
        mats = w.setdefault("materials", [])
        mats.append({
            "id": mid,
            "para": max(0, int(para)),
            "need": label.strip() or "自定义上传素材",
            "query": label.strip(),
            "file": f"materials/{mid}{suffix}",
            "title": upload.filename or mid,
            "source_url": "",
            "license": "自传素材（请确认使用权）",
            "artist": "",
            "selected": True,
            "origin": "upload",
        })
        _log(w, "materials", f"上传素材：{upload.filename or mid}")
    return _update(wid, fn)


# ---------------------------------------------------------------- storyboard / render step

def _ensure_reference_wav() -> Path:
    path = WORKFLOW_DIR / "_ref_silence.wav"
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 12000)
    return path


def _submit_job(wid: str) -> str:
    wf = _load(wid)
    script_text = str(wf.get("script_text") or "").strip()
    if len(script_text) < 200:
        raise RuntimeError("脚本为空或过短")
    form = {
        "copy": script_text,
        "style": "极简细线平涂",
        "aspect_ratio": "16:9",
        "scenes_per_image": "1",
        "task_name": str(wf.get("title") or "English whiteboard")[:60],
        "pen_text": "",
        "include_key_text": "false",
        "include_subtitles": "true",
        "stroke_detail": "light",
        "render_mode": "elements",
        "color_mode": "element",
        "reference_mode": "standard",
        # 2026-12-20: must pass the selected Pocket Take voice; previously the workflow
        # uploaded a silent reference wav and edge mode fell back to Andrew's voice.
        "voice_id": "3f2752da9744",
    }
    resp = httpx.post(f"{API_BASE}/api/jobs", data=form, timeout=120)
    if resp.is_error:
        raise RuntimeError(f"提交白板任务失败：{resp.status_code} {resp.text[:300]}")
    data = resp.json()
    job_id = str(data.get("id") or "")
    if not job_id:
        raise RuntimeError("白板任务没有返回 id")
    _copy_materials_to_job(wid, job_id)
    return job_id


_PERSON_PHOTO_WORDS = re.compile(
    r"\b(portrait|headshot|photo of|picture of|president|prime minister|minister|chancellor|leader|chairman|chair|ceo|king|queen|prince|princess|senator|governor|mayor|official|spokesperson|spokesman|spokeswoman|diplomat|general|politician|economist|founder|trump|biden|powell|putin|xi jinping|zelensky|modi|netanyahu|khamenei|macron|erdogan|mbs|salman)\b",
    flags=re.I,
)
_NON_PERSON_PHOTO = re.compile(r"\b(satellite|tanker|ship|vessel|port|harbou?r|strait|map|pipeline|refinery|rig|barrel|chart|building|street|landscape|city)\b", flags=re.I)


def _material_wants_hand(need: str, title: str) -> bool:
    """Real hand placing only for photos of important people (2026-12-19 user)."""
    need_s = str(need or "")
    if not re.search(r"photo|picture|portrait|headshot|image", need_s, flags=re.I):
        return False
    text = f"{need_s} {title or ''}"
    if _NON_PERSON_PHOTO.search(need_s) and not re.search(r"\b(president|minister|leader|chairman|ceo|king|queen|senator|governor|mayor|official)\b", need_s, flags=re.I):
        return False
    return bool(_PERSON_PHOTO_WORDS.search(text))


def _copy_materials_to_job(wid: str, job_id: str) -> None:
    """Selected workflow materials travel with the job so re-render/revoice keep them."""
    wf = _load(wid)
    wf_dir = _wf_dir(wid)
    paras = (wf.get("script") or {}).get("paragraphs") or []
    selected = [m for m in (wf.get("materials") or []) if m.get("selected")]
    job_dir = JOBS_DIR / job_id
    if not job_dir.is_dir():
        return
    mat_dir = job_dir / "materials"
    specs: list[dict[str, Any]] = []
    for m in selected:
        src = wf_dir / str(m.get("file") or "")
        if not src.is_file():
            continue
        mat_dir.mkdir(parents=True, exist_ok=True)
        dst = mat_dir / src.name
        try:
            shutil.copy2(src, dst)
        except OSError:
            continue
        pi = max(0, min(len(paras) - 1, int(m.get("para") or 0))) if paras else 0
        text = str((paras[pi] if paras else {}).get("text") or "")
        quote = " ".join(text.split()[:10])
        need = str(m.get("need") or "")
        title = str(m.get("title") or "")
        kind = "meme" if (m.get("kind") == "meme" or m.get("origin") == "imgflip" or re.match(r"(?:reaction\s+)?meme", need, flags=re.I)) else "photo"
        use_hand = bool(m.get("use_hand")) or (kind == "photo" and _material_wants_hand(need, title))
        specs.append({
            "file": f"materials/{dst.name}", "kind": kind, "need": need,
            "title": title, "license": str(m.get("license") or ""),
            "source_url": str(m.get("source_url") or ""), "para": pi, "quote": quote,
            "use_hand": use_hand,
        })
    (job_dir / "materials_overlay.json").write_text(
        json.dumps(specs, ensure_ascii=False, indent=1), encoding="utf-8")


def _run_storyboard(wid: str) -> None:
    _set_step(wid, "storyboard", "running", "正在提交白板制作任务…", log="提交白板任务")
    try:
        job_id = _submit_job(wid)

        def fn(w: dict[str, Any]) -> None:
            w["cs_job_id"] = job_id
            w["job"] = {"id": job_id, "status": "queued", "stage": "排队中", "progress": 0}
            _log(w, "storyboard", f"已提交白板任务 {job_id}")
        _update(wid, fn)
        t = threading.Thread(target=_monitor_job, args=(wid, job_id), daemon=True)
        t.start()
    except Exception as exc:  # noqa: BLE001
        _set_step(wid, "storyboard", "error", f"提交任务失败：{exc}", log=f"失败：{exc}")


def _monitor_job(wid: str, job_id: str) -> None:
    last_stage = ""
    while True:
        time.sleep(6)
        try:
            wf = _load(wid)
        except HTTPException:
            return
        if wf.get("cs_job_id") != job_id:
            return  # superseded by a newer run
        try:
            snap = httpx.get(f"{API_BASE}/api/jobs/{job_id}", timeout=30).json()
        except Exception:  # noqa: BLE001
            continue
        status = str(snap.get("status") or "")
        stage = str(snap.get("stage") or "")
        progress = int(snap.get("progress") or 0)

        def fn(w: dict[str, Any]) -> None:
            w["job"] = {"id": job_id, "status": status, "stage": stage, "progress": progress}
            w["steps"]["storyboard"]["message"] = f"{stage}（{progress}%）"
            if stage and stage != last_stage:
                _log(w, "storyboard", f"任务进度：{stage} {progress}%")
        if stage != last_stage:
            last_stage = stage
        try:
            _update(wid, fn)
        except HTTPException:
            return
        if status == "done":
            _finalize_job(wid, job_id)
            return
        if status in ("error", "cancelled"):
            msg = str(snap.get("error") or ("任务已取消" if status == "cancelled" else "任务失败"))
            _set_step(wid, "storyboard", "error", f"白板任务失败：{msg}", log=f"任务失败：{msg}")
            return


def _probe_duration(path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        return float(out.stdout.strip() or 0)
    except Exception:  # noqa: BLE001
        return 0.0


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _para_starts(wid: str, paragraphs: list[dict[str, Any]]) -> list[float]:
    """Paragraph start times (seconds) matched against word_timing.json."""
    wf_dir = _wf_dir(wid)
    words: list[dict[str, Any]] = []
    path = wf_dir / "word_timing.json"
    if path.is_file():
        try:
            words = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            words = []
    ev: list[tuple[str, float]] = []
    for item in words:
        toks = _norm_tokens(str(item.get("text") or ""))
        if toks:
            ev.append((toks[0], float(item.get("offset") or 0)))
    joined = " ".join(t for t, _ in ev)
    starts: list[float | None] = []
    cursor = 0
    for para in paragraphs:
        toks = _norm_tokens(str(para.get("text") or ""))[:6]
        t: float | None = None
        if joined and toks:
            for k in (len(toks), 4, 2):
                pat = " ".join(toks[:k])
                idx = joined.find(pat, cursor)
                if idx >= 0:
                    pos = joined.count(" ", 0, idx)
                    if 0 <= pos < len(ev):
                        t = ev[pos][1]
                    cursor = idx + len(pat)
                    break
        starts.append(t)
    # fill missing with proportional interpolation using text length
    total = _probe_duration(wf_dir / "final_raw.mp4") or _probe_duration(wf_dir / "final.mp4") or 0.0
    if total <= 0 and ev:
        total = ev[-1][1] + 1.0
    lens = [max(1, len(p.get("text") or "")) for p in paragraphs]
    acc = 0.0
    for i in range(len(starts)):
        if starts[i] is None:
            starts[i] = total * (acc / max(1, sum(lens)))
        acc += lens[i]
    # enforce monotonic order
    out: list[float] = []
    prev = 0.0
    for s in starts:
        val = max(float(s or 0.0), prev)
        out.append(val)
        prev = val
    return out


def _make_sticker(src: Path, dst: Path, max_w: int = 420, max_h: int = 320) -> None:
    from PIL import Image, ImageOps

    im = Image.open(src)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg.convert("RGB")
    else:
        im = im.convert("RGB")
    w, h = im.size
    scale = min(1.0, max_w / max(1, w), max_h / max(1, h))
    resample = getattr(Image, "Resampling", Image).LANCZOS
    if scale < 1.0:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), resample)
    im = ImageOps.expand(im, border=8, fill=(255, 255, 255))
    im.save(dst)


def _apply_material_overlays(wid: str, base_video: Path, out_video: Path) -> list[dict[str, Any]]:
    """Overlay selected material stickers at their paragraph start times."""
    from . import server as srv  # noqa: F401  (keeps PIL import path consistent)
    wf = _load(wid)
    mats = [m for m in (wf.get("materials") or []) if m.get("selected")]
    paragraphs = (wf.get("script") or {}).get("paragraphs") or []
    if not mats or not paragraphs:
        shutil.copyfile(base_video, out_video)
        return []
    wf_dir = _wf_dir(wid)
    starts = _para_starts(wid, paragraphs)
    duration = _probe_duration(base_video) or 0.0
    overlays: list[dict[str, Any]] = []
    for i, mat in enumerate(mats):
        src = wf_dir / str(mat.get("file") or "")
        if not src.is_file():
            continue
        sticker = wf_dir / "materials" / f"overlay_{i}.png"
        try:
            _make_sticker(src, sticker)
        except Exception:  # noqa: BLE001
            continue
        pi = max(0, min(len(paragraphs) - 1, int(mat.get("para") or 0)))
        start = float(starts[pi]) + 0.4
        next_start = float(starts[pi + 1]) if pi + 1 < len(starts) else duration
        end = min(start + 4.5, max(start + 1.2, next_start - 0.3), duration - 0.2)
        if end - start < 0.8:
            continue
        overlays.append({"image": str(sticker), "start": start, "end": end})
    if not overlays:
        shutil.copyfile(base_video, out_video)
        return []
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(base_video)]
    for ov in overlays:
        cmd += ["-i", ov["image"]]
    parts = []
    prev = "0:v"
    for i, ov in enumerate(overlays, start=1):
        label = f"v{i}"
        parts.append(
            f"[{prev}][{i}:v]overlay=W-w-40:H-h-52:enable='between(t,{ov['start']:.2f},{ov['end']:.2f})'[{label}]"
        )
        prev = label
    cmd += [
        "-filter_complex", ";".join(parts),
        "-map", f"[{prev}]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", str(out_video),
    ]
    subprocess.run(cmd, check=True, timeout=3600)
    return overlays


def _make_qc_sheet(video: Path, out: Path, count: int = 12, cols: int = 4, width: int = 480) -> None:
    from PIL import Image

    duration = _probe_duration(video)
    if duration <= 0:
        return
    rows = max(1, (count + cols - 1) // cols)
    tiles = []
    tmpdir = out.parent / "_qc_frames"
    tmpdir.mkdir(exist_ok=True)
    for i in range(count):
        t = duration * (i + 0.5) / count
        frame = tmpdir / f"f_{i:02d}.jpg"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                 "-vf", f"scale={width}:-2", str(frame)],
                check=True, timeout=120,
            )
            if frame.is_file():
                tiles.append(Image.open(frame).convert("RGB"))
        except Exception:  # noqa: BLE001
            continue
    if not tiles:
        return
    tile_h = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * width, rows * tile_h), "white")
    for i, tile in enumerate(tiles[: count]):
        x = (i % cols) * width
        y = (i // cols) * tile_h
        sheet.paste(tile, (x, y))
    sheet.save(out, quality=82)


def _finalize_job(wid: str, job_id: str) -> None:
    wf_dir = _wf_dir(wid)
    try:
        # download final video
        with httpx.stream("GET", f"{API_BASE}/api/jobs/{job_id}/download", timeout=300) as r:
            r.raise_for_status()
            raw_path = wf_dir / "final_raw.mp4"
            with raw_path.open("wb") as fh:
                for chunk in r.iter_bytes(chunk_size=1 << 20):
                    fh.write(chunk)
        # copy word timing & gallery
        src_job_dir = JOBS_DIR / job_id
        wt = src_job_dir / "word_timing.json"
        if wt.is_file():
            shutil.copyfile(wt, wf_dir / "word_timing.json")
        gallery: list[dict[str, Any]] = []
        try:
            gal = httpx.get(f"{API_BASE}/api/jobs/{job_id}/gallery", timeout=60).json()
            for item in gal.get("items") or []:
                gallery.append({"name": item.get("name"), "page": item.get("page"), "url": item.get("url")})
        except Exception:  # noqa: BLE001
            pass
        # overlays
        final_path = wf_dir / "final.mp4"
        overlays: list[dict[str, Any]] = []
        job_marker = JOBS_DIR / job_id / "materials_applied.json"
        if job_marker.is_file():
            shutil.copyfile(raw_path, final_path)
            try:
                overlays = list(json.loads(job_marker.read_text(encoding="utf-8")).get("applied") or [])
            except (OSError, json.JSONDecodeError):
                overlays = []
        else:
            try:
                overlays = _apply_material_overlays(wid, raw_path, final_path)
            except Exception as exc:  # noqa: BLE001
                shutil.copyfile(raw_path, final_path)
                _update(wid, lambda w: _log(w, "storyboard", f"素材叠加失败，使用原始成片：{exc}"))
        # qc sheet
        qc_path = wf_dir / "qc_sheet.jpg"
        try:
            _make_qc_sheet(final_path, qc_path)
        except Exception as exc:  # noqa: BLE001
            _update(wid, lambda w: _log(w, "storyboard", f"质检图生成失败：{exc}"))
        scripts = ( _load(wid).get("script") or {}).get("paragraphs") or []
        para_starts = _para_starts(wid, scripts) if scripts else []
        duration = _probe_duration(final_path)

        def fn(w: dict[str, Any]) -> None:
            w["final_video"] = "final.mp4"
            w["qc_sheet"] = "qc_sheet.jpg" if qc_path.is_file() else None
            w["gallery"] = gallery
            w["para_starts"] = para_starts
            w["duration"] = round(duration, 2)
            w["overlays_applied"] = len(overlays)
            w["steps"]["storyboard"].update(status="done", message=f"分镜与插画已生成（{len(gallery)} 个元素图）", updated_at=_now())
            _log(w, "storyboard", f"白板任务完成：{duration:.1f}s，{len(gallery)} 张元素图" + (f"，叠加 {len(overlays)} 张素材" if overlays else "，未叠加素材"))
            w["steps"]["render"].update(status="waiting", message="成片已生成，请观看并确认质检", updated_at=_now())
            _log(w, "render", "成片已下载，等待质检确认")
        _update(wid, fn)
    except Exception as exc:  # noqa: BLE001
        _set_step(wid, "storyboard", "error", f"下载成片失败：{exc}", log=f"下载成片失败：{exc}")


def _approve_qc(wid: str) -> dict[str, Any]:
    def fn(wf: dict[str, Any]) -> None:
        if not (wf_dir_has(wid, "final.mp4")):
            raise HTTPException(400, "成片还没生成")
        wf["steps"]["render"].update(status="done", message="质检通过", updated_at=_now())
        _log(wf, "render", "用户确认质检通过")
    return _update(wid, fn)


def wf_dir_has(wid: str, name: str) -> bool:
    return (_wf_dir(wid) / name).is_file()


# ---------------------------------------------------------------- package step

def _run_package(wid: str) -> None:
    _set_step(wid, "package", "running", "正在生成标题、简介与封面文案…", log="开始生成包装信息")
    try:
        wf = _load(wid)
        script = wf.get("script") or {}
        title = script.get("title") or wf.get("title") or ""
        body = str(wf.get("script_text") or "")
        data = _llm_json(PACKAGE_PROMPT.format(title=title, script=body[:14000]))
        if not isinstance(data, dict):
            raise RuntimeError("包装模型返回结构无效")
        starts = wf.get("para_starts") or []
        packaging = {
            "titles": [str(t).strip() for t in (data.get("titles") or []) if str(t).strip()][:4],
            "description": str(data.get("description") or "").strip(),
            "tags": [str(t).strip() for t in (data.get("tags") or []) if str(t).strip()][:12],
            "thumbnail_text": [str(t).strip() for t in (data.get("thumbnail_text") or []) if str(t).strip()][:4],
            "pinned_comment": str(data.get("pinned_comment") or "").strip(),
            "chapters": [],
        }
        def fmt(sec: float) -> str:
            sec = max(0, int(round(sec)))
            return f"{sec // 60}:{sec % 60:02d}"
        for ch in data.get("chapters") or []:
            if not isinstance(ch, dict):
                continue
            pi = int(ch.get("paragraph") or 0)
            label = str(ch.get("label") or "").strip()
            if not label:
                continue
            ts = starts[pi] if 0 <= pi < len(starts) else None
            packaging["chapters"].append({"paragraph": pi, "label": label, "time": fmt(ts) if ts is not None else ""})

        def fn(w: dict[str, Any]) -> None:
            w["packaging"] = packaging
            w["steps"]["package"].update(status="waiting", message="包装信息已生成，请确认", updated_at=_now())
            _log(w, "package", "包装信息已生成（标题/简介/标签/封面字/章节）")
        _update(wid, fn)
    except Exception as exc:  # noqa: BLE001
        _set_step(wid, "package", "error", f"包装信息生成失败：{exc}", log=f"失败：{exc}")


def _finish(wid: str) -> dict[str, Any]:
    def fn(wf: dict[str, Any]) -> None:
        wf["steps"]["package"].update(status="done", message="已完成", updated_at=_now())
        wf["done"] = True
        _log(wf, "package", "工作流完成")
    return _update(wid, fn)


# ---------------------------------------------------------------- orchestration

def _run_auto(wid: str) -> None:
    """Advance steps until the next human gate."""
    wf = _load(wid)
    st = {k: wf["steps"][k].get("status") for k in STEP_KEYS}
    if st["topic"] == "pending" or (st["topic"] == "error"):
        _run_topic(wid)
        return
    if st["topic"] == "done" and (st["script"] in ("pending", "error")):
        _run_script(wid)
        return
    if st["script"] == "done" and (st["materials"] in ("pending", "error")):
        _run_materials(wid)
        return
    if st["materials"] == "done" and (st["storyboard"] in ("pending", "error")):
        _run_storyboard(wid)
        return
    if st["render"] == "done" and (st["package"] in ("pending", "error")):
        _run_package(wid)
        return


def _start_worker(wid: str, fn: Callable[[str], None]) -> bool:
    with _LOCK:
        if wid in _ACTIVE:
            return False
        _ACTIVE.add(wid)

    def run() -> None:
        try:
            fn(wid)
        finally:
            with _LOCK:
                _ACTIVE.discard(wid)
    threading.Thread(target=run, daemon=True).start()
    return True


def _maybe_auto(wid: str) -> None:
    try:
        wf = _load(wid)
    except HTTPException:
        return
    if wf.get("mode") == "auto" and not wf.get("done"):
        _start_worker(wid, _run_auto)


# ---------------------------------------------------------------- reference video (rea-video)

REA_BIN = Path("/home/hnz/project/rea-video/.venv/bin/rea-video")
YTDLP_BIN = Path("/home/hnz/.venvs/ytdlp_overlay/bin/yt-dlp")


def _reference_update(wid: str, fn: Callable[[dict[str, Any]], None]) -> None:
    def apply(w: dict[str, Any]) -> None:
        ref = w.get("reference") or {"status": "idle", "message": "", "log": []}
        fn(ref)
        w["reference"] = ref
    try:
        _update(wid, apply)
    except HTTPException:
        pass


def _ref_log(ref: dict[str, Any], msg: str) -> None:
    ref.setdefault("log", []).append(f"{datetime.now().strftime('%H:%M:%S')} {msg}")
    ref["log"] = ref["log"][-60:]


def _run_reference(wid: str, url: str = "") -> None:
    wf_dir = _wf_dir(wid)
    video = wf_dir / "reference.mp4"
    out_dir = wf_dir / "rea"
    meta: dict[str, Any] = {}

    def setref(**kw: Any) -> None:
        _reference_update(wid, lambda r: r.update(kw))

    try:
        setref(status="downloading" if url else "running", message="准备参考视频…")
        if url and not video.is_file():
            _reference_update(wid, lambda r: _ref_log(r, f"下载参考视频：{url[:120]}"))
            try:
                m = subprocess.run([str(YTDLP_BIN), "-J", "--skip-download", "--no-playlist", url], capture_output=True, text=True, timeout=120)
                if m.returncode == 0:
                    raw = json.loads(m.stdout)
                    meta = {
                        "title": raw.get("title"),
                        "channel": raw.get("channel") or raw.get("uploader"),
                        "duration": raw.get("duration"),
                        "description": (raw.get("description") or "")[:2000],
                        "webpage_url": raw.get("webpage_url") or url,
                    }
            except Exception:  # noqa: BLE001
                meta = {}
            tmp = wf_dir / "reference_dl.%(ext)s"
            cmd = [str(YTDLP_BIN), "--no-playlist", "-f", "bv*[height<=720]+ba/b[height<=720]/b",
                   "--merge-output-format", "mp4", "-o", str(tmp), url]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            dl = wf_dir / "reference_dl.mp4"
            if not dl.is_file():
                raise RuntimeError(f"视频下载失败：{(p.stderr or p.stdout)[-200:]}")
            dl.replace(video)
        if not video.is_file():
            raise RuntimeError("没有找到参考视频文件")
        setref(status="running", message="rea-video 正在拆解参考视频（镜头 / 运镜 / 制作方式）…")
        cmd = [str(REA_BIN), "decompose", str(video), "-o", str(out_dir),
               "--no-stems", "--no-moments", "--no-ocr", "--no-packaging", "--no-asr", "--no-speakers", "--no-vlm", "--lang", "zh"]
        if shutil.which("systemd-run"):
            cmd = ["systemd-run", "--user", "--unit", f"rea-video-{wid}-{int(time.time())}", "--pipe", "--wait",
                   "-p", "MemoryMax=infinity"] + cmd
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if p.returncode != 0:
            raise RuntimeError(f"rea-video 失败：{(p.stderr or p.stdout)[-300:]}")
        bd_path = out_dir / "breakdown.json"
        if not bd_path.is_file():
            raise RuntimeError("rea-video 没有生成 breakdown.json")
        bd = json.loads(bd_path.read_text(encoding="utf-8"))
        summary = bd.get("summary") or {}
        shots = bd.get("shots") or []
        brief = []
        for sh in shots[:40]:
            if not isinstance(sh, dict):
                continue
            base = sh.get("base") or {}
            brief.append({
                "index": sh.get("index"),
                "start": round(float(sh.get("start") or 0), 1),
                "duration": round(float(sh.get("duration") or 0), 1),
                "label": base.get("label", ""),
            })
        digest_lines = [
            f"参考视频：{meta.get('title') or ''}（{meta.get('channel') or ''}，时长 {summary.get('duration') or meta.get('duration') or '?'} 秒）",
            f"拆解结论：{summary.get('verdict') or ''}",
            f"镜头数：{summary.get('shots') or len(shots)}；平均镜头 {summary.get('avg_shot_s') or '?'} 秒；转场：{json.dumps(summary.get('transitions') or {}, ensure_ascii=False)}",
            "前 40 镜（起始秒/时长秒/类型）：" + "；".join(f"#{b['index']} {b['start']}s {b['duration']}s {b['label']}" for b in brief),
        ]
        if meta.get("description"):
            digest_lines.append("参考视频简介：" + str(meta.get("description"))[:800])
        digest = "\n".join(digest_lines)

        def fn(ref: dict[str, Any]) -> None:
            report = out_dir / "report.html"
            storyboard = out_dir / "storyboard.jpg"
            ref.update({
                "status": "done",
                "message": f"拆解完成：{summary.get('shots') or len(shots)} 个镜头，平均 {summary.get('avg_shot_s') or '?'} 秒",
                "meta": meta,
                "verdict": summary.get("verdict") or "",
                "shots": summary.get("shots") or len(shots),
                "avg_shot_s": summary.get("avg_shot_s"),
                "duration": summary.get("duration") or meta.get("duration"),
                "digest": digest,
                "shots_brief": brief,
                "report": "rea/report.html" if report.is_file() else None,
                "storyboard": "rea/storyboard.jpg" if storyboard.is_file() else None,
            })
            _ref_log(ref, "参考视频拆解完成")
        _reference_update(wid, fn)
    except Exception as exc:  # noqa: BLE001
        def fn_err(ref: dict[str, Any]) -> None:
            ref["status"] = "error"
            ref["message"] = f"拆解失败：{str(exc)[:300]}"
            _ref_log(ref, f"拆解失败：{str(exc)[:300]}")
        _reference_update(wid, fn_err)


# ---------------------------------------------------------------- YouTube publish

YT_TOKEN_PATH = STATE_DIR / "youtube_token.json"
YT_CLIENT_PATH = STATE_DIR / "youtube_client_secret.json"
YT_DEFAULT_CLIENT_PATH = Path.home() / "文档/google账号/yuhengchen20200220@gmail.com/youtube/client_secret.json"
YT_REDIRECT_URI = "http://localhost:8765/"
YT_SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.force-ssl"
_YT_CACHE: dict[str, Any] = {}


def _yt_client() -> tuple[str, str]:
    for path in (YT_CLIENT_PATH, YT_DEFAULT_CLIENT_PATH):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            inst = data.get("installed") or data.get("web") or {}
            if inst.get("client_id") and inst.get("client_secret"):
                return str(inst["client_id"]), str(inst["client_secret"])
    raise HTTPException(400, "没有找到 Google OAuth client_secret.json")


def _yt_token() -> dict[str, Any] | None:
    if not YT_TOKEN_PATH.is_file():
        return None
    try:
        return json.loads(YT_TOKEN_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _yt_access_token(force: bool = False) -> str:
    tok = _yt_token()
    if not tok or not tok.get("refresh_token"):
        raise HTTPException(400, "YouTube 未授权，请先完成频道授权")
    if not force and _YT_CACHE.get("token") and time.time() < float(_YT_CACHE.get("exp", 0)) - 60:
        return str(_YT_CACHE["token"])
    cid, csec = _yt_client()
    r = httpx.post("https://oauth2.googleapis.com/token", data={
        "client_id": tok.get("client_id") or cid,
        "client_secret": tok.get("client_secret") or csec,
        "refresh_token": tok["refresh_token"],
        "grant_type": "refresh_token",
    }, timeout=30)
    if r.status_code != 200:
        raise HTTPException(400, f"YouTube 授权刷新失败：{r.text[:200]}")
    data = r.json()
    _YT_CACHE["token"] = data.get("access_token")
    _YT_CACHE["exp"] = time.time() + float(data.get("expires_in") or 3600)
    return str(data["access_token"])


def _yt_channel() -> dict[str, Any]:
    token = _yt_access_token()
    r = httpx.get("https://www.googleapis.com/youtube/v3/channels",
                  params={"part": "snippet,statistics", "mine": "true"},
                  headers={"Authorization": f"Bearer {token}"}, timeout=30)
    if r.status_code != 200:
        raise HTTPException(400, f"读取 YouTube 频道失败：{r.text[:200]}")
    items = r.json().get("items") or []
    if not items:
        raise HTTPException(400, "该授权账号下没有 YouTube 频道")
    it = items[0]
    return {"channel_id": it.get("id"),
            "channel_title": (it.get("snippet") or {}).get("title") or "",
            "subscriber_count": (it.get("statistics") or {}).get("subscriberCount")}


@router.get("/api/workflow/youtube/status")
def youtube_status() -> dict[str, Any]:
    tok = _yt_token()
    if not tok:
        return {"connected": False, "message": "尚未授权 YouTube 频道", "has_token": False}
    try:
        info = _yt_channel()
        return {"connected": True, **info, "has_token": True}
    except HTTPException as exc:
        return {"connected": False, "message": str(exc.detail), "has_token": True}


@router.post("/api/workflow/youtube/auth-url")
def youtube_auth_url() -> dict[str, Any]:
    from urllib.parse import urlencode
    cid, _ = _yt_client()
    params = {
        "client_id": cid,
        "redirect_uri": YT_REDIRECT_URI,
        "response_type": "code",
        "scope": YT_SCOPES,
        "access_type": "offline",
        "prompt": "consent",
    }
    return {"url": "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)}


@router.post("/api/workflow/youtube/exchange")
def youtube_exchange(payload: dict[str, Any]) -> dict[str, Any]:
    from urllib.parse import unquote
    text = str(payload.get("redirect_url") or payload.get("code") or "").strip()
    if not text:
        raise HTTPException(400, "请粘贴授权后地址栏的完整链接")
    m = re.search(r"[?&]code=([^&#]+)", text)
    code = unquote(m.group(1)) if m else text
    cid, csec = _yt_client()
    r = httpx.post("https://oauth2.googleapis.com/token", data={
        "code": code, "client_id": cid, "client_secret": csec,
        "redirect_uri": YT_REDIRECT_URI, "grant_type": "authorization_code",
    }, timeout=30)
    if r.status_code != 200:
        raise HTTPException(400, f"授权码换取令牌失败：{r.text[:300]}")
    data = r.json()
    if not data.get("refresh_token"):
        raise HTTPException(400, "返回里没有 refresh_token；请重新生成授权链接并同意")
    token = {
        "refresh_token": data["refresh_token"],
        "client_id": cid,
        "client_secret": csec,
        "token_uri": "https://oauth2.googleapis.com/token",
        "scopes": YT_SCOPES.split(),
        "created_at": _now(),
    }
    YT_TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    YT_TOKEN_PATH.write_text(json.dumps(token, ensure_ascii=False, indent=1), encoding="utf-8")
    os.chmod(YT_TOKEN_PATH, 0o600)
    _YT_CACHE.clear()
    try:
        return {"connected": True, **_yt_channel()}
    except HTTPException as exc:
        return {"connected": False, "message": str(exc.detail)}


def _yt_upload_video(video: Path, title: str, description: str, tags: list[str], privacy: str, publish_at: str) -> dict[str, Any]:
    token = _yt_access_token()
    status: dict[str, Any] = {"privacyStatus": "private" if publish_at else privacy, "selfDeclaredMadeForKids": False}
    if publish_at:
        status["publishAt"] = publish_at
    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags[:15],
            "categoryId": "22",
            "defaultLanguage": "en",
        },
        "status": status,
    }
    size = video.stat().st_size
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Length": str(size),
        "X-Upload-Content-Type": "video/mp4",
    }
    r = httpx.post("https://www.googleapis.com/upload/youtube/v3/videos",
                   params={"uploadType": "resumable", "part": "snippet,status"},
                   headers=headers, json=body, timeout=60)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"初始化上传失败：{r.status_code} {r.text[:250]}")
    upload_url = r.headers.get("location") or r.headers.get("Location")
    if not upload_url:
        raise RuntimeError("没有拿到上传地址")

    def chunks():
        with video.open("rb") as fh:
            while True:
                buf = fh.read(1 << 20)
                if not buf:
                    break
                yield buf

    with httpx.Client(timeout=httpx.Timeout(connect=60, read=1800, write=1800, pool=60)) as client:
        r2 = client.put(upload_url, headers={"Content-Type": "video/mp4", "Content-Length": str(size)}, content=chunks())
    if r2.status_code not in (200, 201):
        raise RuntimeError(f"上传失败：{r2.status_code} {r2.text[:250]}")
    data = r2.json()
    vid = data.get("id") or ""
    if not vid:
        raise RuntimeError("YouTube 没有返回 video id")
    return {"video_id": vid, "url": f"https://youtu.be/{vid}", "privacy": "private" if publish_at else privacy, "publish_at": publish_at or None}


def _publish_worker(wid: str, payload: dict[str, Any]) -> None:
    from datetime import timezone
    wf = _load(wid)
    video = _wf_dir(wid) / "final.mp4"
    title = str(payload.get("title") or "").strip()
    description = str(payload.get("description") or "").strip()
    tags = [str(t).strip() for t in (payload.get("tags") or []) if str(t).strip()]
    privacy = str(payload.get("privacy") or "public")
    if privacy not in ("public", "unlisted", "private"):
        privacy = "public"
    publish_at_raw = str(payload.get("publish_at") or "").strip()
    publish_at = ""

    def note(status: str, message: str = "", **kw: Any) -> None:
        def fn(w: dict[str, Any]) -> None:
            w["publish"] = {"status": status, "message": message, "title": title, "privacy": privacy,
                            "publish_at": publish_at or None, **kw, "updated_at": _now()}
            _log(w, "package", message or status)
        _update(wid, fn)

    try:
        if not title:
            raise RuntimeError("标题不能为空")
        if publish_at_raw:
            s = publish_at_raw.replace(" ", "T")
            try:
                dt = datetime.fromisoformat(s)
            except ValueError as exc:
                raise RuntimeError("定时时间格式无效") from exc
            if dt.tzinfo is None:
                dt = dt.astimezone()
            dt_utc = dt.astimezone(timezone.utc)
            if dt_utc <= datetime.now(timezone.utc):
                raise RuntimeError("定时发布时间必须晚于现在")
            publish_at = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        if not video.is_file():
            raise RuntimeError("成片文件不存在")
        note("uploading", "正在上传到 YouTube…")
        res = _yt_upload_video(video, title, description, tags, privacy, publish_at)
        label = f"已上传到 YouTube（定时 {publish_at}）" if publish_at else ("已公开发布到 YouTube" if privacy == "public" else "已上传到 YouTube（未公开）")
        note("done", label, **res)
    except Exception as exc:  # noqa: BLE001
        note("error", f"上传失败：{str(exc)[:300]}")


# ---------------------------------------------------------------- API

def _require_not_active(wid: str) -> None:
    with _LOCK:
        if wid in _ACTIVE:
            raise HTTPException(409, "该工作流正在执行，请稍候")
        wf = _load(wid)
        job = wf.get("job") or {}
        if job.get("status") in ("queued", "running"):
            raise HTTPException(409, "白板任务正在执行，请稍候")


@router.get("/api/workflow")
def list_workflows() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    if WORKFLOW_DIR.is_dir():
        for d in sorted(WORKFLOW_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            path = d / "workflow.json"
            if not path.is_file():
                continue
            try:
                items.append(_summary(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, json.JSONDecodeError):
                continue
    return {"items": items}


@router.post("/api/workflow")
def create_workflow(payload: dict[str, Any]) -> dict[str, Any]:
    seed = str(payload.get("seed") or "").strip()
    mode = "auto" if str(payload.get("mode") or "manual") == "auto" else "manual"
    if len(seed) > 2000:
        raise HTTPException(400, "选题方向最多 2000 字")
    wid = _new_id()
    wf_dir = WORKFLOW_DIR / wid
    wf_dir.mkdir(parents=True, exist_ok=True)
    now = _now()
    wf = {
        "id": wid,
        "seed": seed,
        "title": str(payload.get("title") or "").strip()[:120] or "未命名工作流",
        "mode": mode,
        "created_at": now,
        "updated_at": now,
        "steps": {k: {"status": "pending", "message": "", "log": [], "updated_at": now} for k in STEP_KEYS},
        "topics": [],
        "topic": None,
        "topic_index": None,
        "script": None,
        "script_text": "",
        "script_approved": False,
        "materials": [],
        "materials_searched": False,
        "materials_approved": False,
        "job": None,
        "cs_job_id": None,
        "gallery": [],
        "final_video": None,
        "qc_sheet": None,
        "para_starts": [],
        "duration": 0,
        "overlays_applied": 0,
        "packaging": None,
        "done": False,
        "reference": None,
        "publish": None,
        "auto_review": {"status": "not_implemented", "passed": None, "checks": [], "note": "自动审核占位：后续接入，不通过不允许发布；当前以人工质检通过为准"},
    }
    with _LOCK:
        _save(wf)
    if mode == "auto":
        _maybe_auto(wid)
    return _load(wid)


@router.get("/api/workflow/{wid}")
def get_workflow(wid: str) -> dict[str, Any]:
    return _load(wid)


@router.delete("/api/workflow/{wid}")
def delete_workflow(wid: str) -> dict[str, Any]:
    wf = _load(wid)
    job = wf.get("job") or {}
    if job.get("status") in ("queued", "running"):
        try:
            httpx.post(f"{API_BASE}/api/jobs/{job.get('id')}/cancel", timeout=30)
        except Exception:  # noqa: BLE001
            pass
    shutil.rmtree(_wf_dir(wid), ignore_errors=True)
    return {"deleted": True, "id": wid}


@router.post("/api/workflow/{wid}/run")
def run_step(wid: str, payload: dict[str, Any]) -> dict[str, Any]:
    step = str(payload.get("step") or "")
    if step not in STEP_KEYS and step != "auto":
        raise HTTPException(400, "未知步骤")
    _require_not_active(wid)
    wf = _load(wid)
    if step == "script" and not wf.get("topic"):
        raise HTTPException(400, "请先选择一个选题")
    if step in ("materials",) and not wf.get("script"):
        raise HTTPException(400, "请先生成并确认脚本")
    if step == "storyboard" and not wf.get("script_approved"):
        raise HTTPException(400, "请先确认脚本")
    if step == "package" and not (wf.get("final_video") or (wf.get("steps", {}).get("render", {}).get("status") == "done")):
        raise HTTPException(400, "请先完成成片质检")
    if step == "auto":
        _start_worker(wid, _run_auto)
    elif step == "topic":
        _start_worker(wid, _run_topic)
    elif step == "script":
        _start_worker(wid, _run_script)
    elif step == "materials":
        _start_worker(wid, _run_materials)
    elif step == "storyboard":
        _start_worker(wid, _run_storyboard)
    elif step == "package":
        _start_worker(wid, _run_package)
    return _load(wid)


@router.post("/api/workflow/{wid}/mode")
def set_mode(wid: str, payload: dict[str, Any]) -> dict[str, Any]:
    mode = "auto" if str(payload.get("mode") or "manual") == "auto" else "manual"
    _update(wid, lambda w: w.__setitem__("mode", mode))
    if mode == "auto":
        _maybe_auto(wid)
    return _load(wid)


@router.post("/api/workflow/{wid}/select-topic")
def select_topic(wid: str, payload: dict[str, Any]) -> dict[str, Any]:
    wf = _select_topic(wid, int(payload.get("index", -1)))
    _maybe_auto(wid)
    return wf


@router.post("/api/workflow/{wid}/set-topic")
def set_topic(wid: str, payload: dict[str, Any]) -> dict[str, Any]:
    wf = _set_topic(wid, str(payload.get("title") or ""), str(payload.get("hook") or ""))
    _maybe_auto(wid)
    return wf


@router.post("/api/workflow/{wid}/save-script")
def save_script(wid: str, payload: dict[str, Any]) -> dict[str, Any]:
    return _save_script_text(wid, str(payload.get("text") or ""))


@router.post("/api/workflow/{wid}/approve-script")
def approve_script(wid: str) -> dict[str, Any]:
    wf = _approve_script(wid)
    _maybe_auto(wid)
    return wf


@router.post("/api/workflow/{wid}/select-materials")
def select_materials(wid: str, payload: dict[str, Any]) -> dict[str, Any]:
    ids = payload.get("ids") or []
    if not isinstance(ids, list):
        raise HTTPException(400, "ids 必须是数组")
    wf = _select_materials(wid, [str(x) for x in ids], approved=True)
    _maybe_auto(wid)
    return wf


@router.post("/api/workflow/{wid}/upload-material")
async def upload_material(wid: str, file: UploadFile = File(...), para: int = Form(0), label: str = Form("")) -> dict[str, Any]:
    return await _save_upload(wid, file, para, label)


@router.post("/api/workflow/{wid}/approve-qc")
def approve_qc(wid: str) -> dict[str, Any]:
    wf = _approve_qc(wid)
    _maybe_auto(wid)
    return wf


@router.post("/api/workflow/{wid}/finish")
def finish(wid: str) -> dict[str, Any]:
    return _finish(wid)


@router.post("/api/workflow/{wid}/reference")
def start_reference(wid: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = str(payload.get("url") or "").strip()
    if not url or not re.match(r"^https?://", url):
        raise HTTPException(400, "请输入有效的参考视频链接（http/https）")
    _require_not_active(wid)
    _reference_update(wid, lambda r: r.update({"url": url, "status": "starting", "message": "准备开始…", "log": [], "digest": None}))
    _start_worker(wid, lambda w: _run_reference(w, url))
    return _load(wid)


@router.post("/api/workflow/{wid}/reference/upload")
async def upload_reference(wid: str, file: UploadFile = File(...)) -> dict[str, Any]:
    _require_not_active(wid)
    wf_dir = _wf_dir(wid)
    target = wf_dir / "reference.mp4"
    with target.open("wb") as fh:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    _reference_update(wid, lambda r: r.update({"url": "", "status": "starting", "message": "已上传参考视频，准备拆解…", "log": [], "digest": None}))
    _start_worker(wid, lambda w: _run_reference(w, ""))
    return _load(wid)


@router.post("/api/workflow/{wid}/publish")
def publish_video(wid: str, payload: dict[str, Any]) -> dict[str, Any]:
    wf = _load(wid)
    if wf["steps"]["render"]["status"] != "done":
        raise HTTPException(400, "请先通过质检（自动审核尚未接入，当前以人工质检通过为准）")
    if not (_wf_dir(wid) / "final.mp4").is_file():
        raise HTTPException(400, "成片文件不存在")
    _require_not_active(wid)
    _start_worker(wid, lambda w: _publish_worker(w, payload))
    return _load(wid)


@router.get("/api/workflow/{wid}/file/{path:path}")
def workflow_file(wid: str, path: str) -> FileResponse:
    base = _wf_dir(wid).resolve()
    target = (base / path).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise HTTPException(404, "文件不存在") from exc
    if not target.is_file():
        raise HTTPException(404, "文件不存在")
    media = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    return FileResponse(target, media_type=media)
