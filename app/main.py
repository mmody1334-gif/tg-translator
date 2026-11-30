from __future__ import annotations

import asyncio
import os
import time
import uuid
from datetime import date
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .scraper import HEADERS, iter_channel, normalize_channel
from .translator import LANGS, Gemini, GoogleFree, read_images_cached, translate_texts_cached

STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_JOBS = 30

app = FastAPI(title="Telegram Channel Translator")
JOBS: dict[str, dict] = {}


class JobIn(BaseModel):
    channel: str
    lang: str = Field("ar", pattern="^(ar|en)$")
    ocr: bool = True
    max_posts: int = Field(0, ge=0, le=100000)  # 0 = whole channel
    since: date | None = None  # only posts from this day until today
    gemini_key: str = ""
    text_engine: str = Field("auto", pattern="^(auto|gemini|google)$")


async def run_job(job: dict, req: JobIn) -> None:
    key = (req.gemini_key or os.getenv("GEMINI_API_KEY", "")).strip()
    async with httpx.AsyncClient(headers=HEADERS, timeout=60, follow_redirects=True) as client:
        gemini = Gemini(client, key) if key else None
        if req.text_engine == "gemini" and not gemini:
            raise RuntimeError("اخترت Gemini للنص لكن ما فيه مفتاح.")
        if req.ocr and not gemini:
            job["warnings"].append("قراءة الصور تحتاج مفتاح Gemini — سيتم ترجمة النصوص فقط.")
        text_engine = gemini if (req.text_engine == "gemini" or (req.text_engine == "auto" and gemini)) else GoogleFree(client)
        job["engine"] = text_engine.name

        async for info, posts in iter_channel(job["channel"], req.max_posts or None, client, req.since):
            if job["cancel"]:
                break
            job["info"] = info.__dict__
            job["status"] = "translating"

            with_text = [p for p in posts if p.text]
            trs = await translate_texts_cached(text_engine, [p.text for p in with_text], req.lang)
            for p, t in zip(with_text, trs):
                p.text_tr = t

            if req.ocr and gemini:
                urls = [u for p in posts for u in p.images]
                if urls:
                    res = await read_images_cached(gemini, client, urls, req.lang)
                    k = 0
                    for p in posts:
                        for u in p.images:
                            p.images_tr.append({"url": u, "text": res[k]["text"], "text_tr": res[k]["tr"]})
                            k += 1
            for p in posts:
                if not p.images_tr:
                    p.images_tr = [{"url": u, "text": "", "text_tr": ""} for u in p.images]
                job["posts"].append(p.to_dict())
            job["updated"] = time.time()
            if job["cancel"]:
                break


async def job_wrapper(job: dict, req: JobIn) -> None:
    try:
        await run_job(job, req)
        job["status"] = "cancelled" if job["cancel"] else "done"
        if not job["posts"] and job["status"] == "done":
            job["warnings"].append("ما فيه منشورات في هذي الفترة.")
    except Exception as e:  # noqa: BLE001
        job["status"] = "error"
        job["error"] = str(e)
    job["updated"] = time.time()


@app.post("/api/jobs")
async def create_job(req: JobIn):
    try:
        channel = normalize_channel(req.channel)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if len(JOBS) >= MAX_JOBS:  # drop the oldest finished jobs
        for jid in sorted(JOBS, key=lambda j: JOBS[j]["updated"])[: len(JOBS) - MAX_JOBS + 1]:
            if JOBS[jid]["status"] in ("done", "error", "cancelled"):
                JOBS.pop(jid)
    jid = uuid.uuid4().hex[:12]
    job = {
        "id": jid, "channel": channel, "lang": req.lang, "status": "fetching", "engine": "",
        "info": {}, "posts": [], "warnings": [], "error": "", "cancel": False,
        "created": time.time(), "updated": time.time(),
    }
    JOBS[jid] = job
    job["task"] = asyncio.create_task(job_wrapper(job, req))
    return {"id": jid, "channel": channel}


@app.get("/api/jobs/{jid}")
async def get_job(jid: str, since: int = 0):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "المهمة غير موجودة (ربما أُعيد تشغيل السيرفر)")
    return {k: v for k, v in job.items() if k not in ("posts", "task", "cancel")} | {
        "total": len(job["posts"]),
        "posts": job["posts"][since:],
    }


@app.post("/api/jobs/{jid}/cancel")
async def cancel_job(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404)
    job["cancel"] = True
    return {"ok": True}


@app.get("/api/config")
async def config():
    return {"server_has_gemini_key": bool(os.getenv("GEMINI_API_KEY")), "langs": LANGS}


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
