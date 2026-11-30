"""Translation engines.

- Text:   Gemini (if an API key is provided) or the free Google Translate web endpoint.
- Images: Gemini vision reads the text inside each image and translates it.
          (Needs a free Gemini key from https://aistudio.google.com/apikey)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import sqlite3
import time

import httpx

LANGS = {"ar": "Arabic", "en": "English"}
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "auto")  # "auto" = newest available Flash model
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_MODEL_RE = re.compile(r"^models/gemini-(\d+(?:\.\d+)?)-flash(-lite)?$")
_model_cache: dict[str, list[str]] = {}
# free tier is ~10 requests/minute for flash models; stay under it by default
GEMINI_MIN_INTERVAL = float(os.getenv("GEMINI_MIN_INTERVAL", "6.5"))
TEXT_BATCH = int(os.getenv("TEXT_BATCH", "15"))
IMAGE_BATCH = int(os.getenv("IMAGE_BATCH", "4"))


# ---------------------------------------------------------------- cache
class Cache:
    """Translations are cached on disk so re-running a channel costs nothing."""

    def __init__(self, path: str = os.getenv("CACHE_PATH", "cache.sqlite3")):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS t (k TEXT PRIMARY KEY, v TEXT)")
        self.db.commit()

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    def get(self, k: str):
        row = self.db.execute("SELECT v FROM t WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, k: str, v) -> None:
        self.db.execute("INSERT OR REPLACE INTO t VALUES (?,?)", (k, json.dumps(v, ensure_ascii=False)))
        self.db.commit()


CACHE = Cache()


def _json_from(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


# ---------------------------------------------------------------- engines
class GoogleFree:
    """Unofficial free endpoint. No key, text only."""

    name = "google"

    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    async def _one(self, text: str, target: str) -> str:
        out = []
        # endpoint rejects very long strings; split by paragraphs
        chunks, cur = [], ""
        for para in text.split("\n"):
            if len(cur) + len(para) > 1800:
                chunks.append(cur)
                cur = ""
            cur += para + "\n"
        chunks.append(cur)
        for ch in chunks:
            if not ch.strip():
                out.append(ch)
                continue
            for attempt in range(4):
                try:
                    r = await self.client.get(
                        "https://translate.googleapis.com/translate_a/single",
                        params={"client": "gtx", "sl": "auto", "tl": target, "dt": "t", "q": ch},
                    )
                    r.raise_for_status()
                    out.append("".join(seg[0] for seg in r.json()[0] if seg[0]))
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2 * (attempt + 1))
        return "".join(out).strip()

    async def translate_texts(self, texts: list[str], target: str) -> list[str]:
        sem = asyncio.Semaphore(4)

        async def run(t):
            async with sem:
                return await self._one(t, target)

        return await asyncio.gather(*(run(t) for t in texts))


class Gemini:
    name = "gemini"

    def __init__(self, client: httpx.AsyncClient, api_key: str):
        self.client = client
        self.key = api_key
        self.headers = {"x-goog-api-key": api_key}  # key in header, never in URLs or error messages
        self._last = 0.0
        self._lock = asyncio.Lock()
        self.models: list[str] = []

    async def _candidates(self) -> list[str]:
        """Best Flash models this key can use, newest first (non-lite before lite)."""
        if GEMINI_MODEL != "auto":
            return [GEMINI_MODEL]
        ck = hashlib.sha256(self.key.encode()).hexdigest()
        if ck in _model_cache:
            return _model_cache[ck]
        r = await self.client.get(f"{GEMINI_BASE}/models", params={"pageSize": 1000}, headers=self.headers)
        if r.status_code in (400, 401, 403):
            raise RuntimeError(f"مفتاح Gemini غير صالح أو غير مفعّل (HTTP {r.status_code}).")
        r.raise_for_status()
        found = []
        for m in r.json().get("models", []):
            mm = _MODEL_RE.match(m.get("name", ""))
            if mm and "generateContent" in m.get("supportedGenerationMethods", []):
                found.append((bool(mm.group(2)), -float(mm.group(1)), m["name"].split("/", 1)[1]))
        found.sort()
        _model_cache[ck] = [n for _, _, n in found] or ["gemini-flash-latest"]
        return _model_cache[ck]

    async def _call(self, parts: list[dict]) -> str:
        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }
        if not self.models:
            self.models = list(await self._candidates())
        attempt = 0
        last_net = ""
        while attempt < 6:
            async with self._lock:  # respect free-tier rate limit
                wait = self._last + GEMINI_MIN_INTERVAL - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                self._last = time.monotonic()
            model = self.models[0]
            try:
                r = await self.client.post(
                    f"{GEMINI_BASE}/models/{model}:generateContent",
                    headers=self.headers, json=body, timeout=180,
                )
            except httpx.TransportError as e:  # timeouts / dropped connections: retry, then say what happened
                attempt += 1
                last_net = f"{type(e).__name__} {e}".strip()
                await asyncio.sleep(min(30, 5 * attempt))
                continue
            if r.status_code == 404:  # model retired / not available for this key: try the next one
                self.models.pop(0)
                if not self.models:
                    raise RuntimeError("ما فيه موديل Gemini Flash متاح لهذا المفتاح.")
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                attempt += 1
                await asyncio.sleep(min(60, 8 * attempt))
                continue
            if r.status_code in (400, 401, 403):
                try:
                    msg = r.json()["error"]["message"][:200]
                except Exception:
                    msg = f"HTTP {r.status_code}"
                raise RuntimeError("مفتاح Gemini غير صالح أو غير مفعّل: " + msg)
            if r.status_code >= 400:
                raise RuntimeError(f"خطأ من Gemini (HTTP {r.status_code})")
            data = r.json()
            try:
                return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
            except (KeyError, IndexError):
                return "[]"  # blocked / empty response
        if last_net:
            raise RuntimeError("تعذر الاتصال بـ Gemini: " + last_net)
        raise RuntimeError("Gemini مشغول أو تجاوزت الحد اليومي المجاني. جرّب لاحقًا.")

    async def translate_texts(self, texts: list[str], target: str) -> list[str]:
        lang = LANGS[target]
        items = [{"i": i, "text": t} for i, t in enumerate(texts)]
        prompt = (
            f"Translate each item's text into natural, fluent {lang}. "
            "Keep emojis, links, @mentions, #hashtags and line breaks. "
            f"If a text is already in {lang}, return it unchanged. "
            'Return ONLY a JSON array: [{"i": <index>, "t": "<translation>"}].\n\n'
            + json.dumps(items, ensure_ascii=False)
        )
        res = _json_from(await self._call([{"text": prompt}]))
        out = {int(x["i"]): x.get("t", "") for x in res if isinstance(x, dict) and "i" in x}
        return [out.get(i, "") for i in range(len(texts))]

    async def read_images(self, images: list[bytes], target: str) -> list[dict]:
        lang = LANGS[target]
        parts: list[dict] = [{
            "text": (
                f"You get {len(images)} images, numbered from 0 in order. For each image, "
                "extract ALL readable text exactly as written (any language), then translate "
                f"it into {lang}. If an image has no meaningful text, use empty strings. "
                'Return ONLY a JSON array: [{"i": <index>, "text": "<original>", "tr": "<translation>"}].'
            )
        }]
        for b in images:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b).decode()}})
        res = _json_from(await self._call(parts))
        out = {int(x["i"]): x for x in res if isinstance(x, dict) and "i" in x}
        return [{"text": out.get(i, {}).get("text", ""), "tr": out.get(i, {}).get("tr", "")} for i in range(len(images))]


# ---------------------------------------------------------------- high level
async def translate_texts_cached(engine, texts: list[str], target: str) -> list[str]:
    result: list[str | None] = []
    todo: list[int] = []
    for i, t in enumerate(texts):
        v = CACHE.get(Cache.key("t", engine.name, target, t))
        result.append(v)
        if v is None:
            todo.append(i)
    for s in range(0, len(todo), TEXT_BATCH):
        idx = todo[s : s + TEXT_BATCH]
        tr = await engine.translate_texts([texts[i] for i in idx], target)
        for i, v in zip(idx, tr):
            result[i] = v
            if v:
                CACHE.set(Cache.key("t", engine.name, target, texts[i]), v)
    return [r or "" for r in result]


async def read_images_cached(gemini: Gemini, fetch, urls: list[str], target: str) -> list[dict]:
    """fetch: async callable(url) -> bytes"""
    result: list[dict | None] = []
    todo: list[int] = []
    for i, u in enumerate(urls):
        v = CACHE.get(Cache.key("img", target, u.split("?")[0]))
        result.append(v)
        if v is None:
            todo.append(i)
    for s in range(0, len(todo), IMAGE_BATCH):
        idx = todo[s : s + IMAGE_BATCH]
        blobs, ok = [], []
        for i in idx:
            try:
                data = await fetch(urls[i])
                if not data:
                    raise ValueError
                blobs.append(data)
                ok.append(i)
            except Exception:
                result[i] = {"text": "", "tr": "", "error": "تعذر تحميل الصورة"}
        if not blobs:
            continue
        res = await gemini.read_images(blobs, target)
        for i, v in zip(ok, res):
            result[i] = v
            CACHE.set(Cache.key("img", target, urls[i].split("?")[0]), v)
    return [r or {"text": "", "tr": ""} for r in result]
