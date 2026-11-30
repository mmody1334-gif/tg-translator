from __future__ import annotations

import asyncio
import hmac
import os
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .scraper import HEADERS, NoPreview, iter_channel, normalize_channel
from .tg_account import ACCOUNT
from .translator import LANGS, Gemini, GoogleFree, read_images_cached, translate_texts_cached

STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_JOBS = 30
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

NO_PREVIEW_MSG = {
    "group": "هذا الرابط لمجموعة وليس قناة — المجموعات تحتاج تسجيل دخول بحساب تيليجرام (⚙️ الإعدادات).",
    "no_preview": "القناة قافلة المعاينة العامة — تحتاج تسجيل دخول بحساب تيليجرام (⚙️ الإعدادات).",
    "not_found": "القناة غير موجودة أو خاصة.",
}

app = FastAPI(title="Telegram Channel Translator")
JOBS: dict[str, dict] = {}


@app.on_event("startup")
async def _startup():
    try:
        await ACCOUNT.start()
    except Exception as e:  # noqa: BLE001
        print("Telegram account not started:", e)


def check_admin(pw: str | None) -> None:
    if not ADMIN_PASSWORD:
        raise HTTPException(403, "لازم تضيف ADMIN_PASSWORD في إعدادات السيرفر (Environment) قبل ربط حساب تيليجرام.")
    if not pw or not hmac.compare_digest(pw, ADMIN_PASSWORD):
        raise HTTPException(401, "كلمة مرور المدير غير صحيحة.")


class JobIn(BaseModel):
    channel: str
    lang: str = Field("ar", pattern="^(ar|en)$")
    ocr: bool = True
    max_posts: int = Field(0, ge=0, le=100000)  # 0 = everything
    since: date | None = None  # only posts from this day until today
    gemini_key: str = ""
    text_engine: str = Field("auto", pattern="^(auto|gemini|google)$")
    source: str = Field("auto", pattern="^(auto|web|account)$")
    admin_password: str = ""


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

        def use_account():
            if not ACCOUNT.ready:
                raise RuntimeError("حساب تيليجرام غير مربوط. اربطه من ⚙️ الإعدادات.")
            job["source"] = "account"
            return ACCOUNT.iter_chat(job["channel"], req.max_posts or None, req.since)

        async def web_fetch(url: str) -> bytes:
            r = await client.get(url, timeout=60)
            r.raise_for_status()
            return r.content

        async def account_fetch(url: str) -> bytes | None:
            _, _, _, chat, mid = url.split("/", 4)
            return await ACCOUNT.media(chat, int(mid))

        if req.source == "account":
            pages = use_account()
        else:
            pages = iter_channel(job["channel"], req.max_posts or None, client, req.since)
            job["source"] = "web"

        first = True
        while True:
            try:
                info, posts = await pages.__anext__()
            except StopAsyncIteration:
                break
            except NoPreview as e:
                if not first:
                    break
                if req.source == "auto" and ACCOUNT.ready:
                    check_admin(req.admin_password)
                    pages = use_account()
                    continue
                raise RuntimeError(NO_PREVIEW_MSG.get(str(e), str(e)))
            first = False
            if job["cancel"]:
                break
            job["info"] = info.__dict__
            job["status"] = "translating"

            with_text = [p for p in posts if p.text]
            try:
                trs = await translate_texts_cached(text_engine, [p.text for p in with_text], req.lang)
            except Exception as e:  # noqa: BLE001
                if text_engine.name != "gemini":
                    raise
                job["warnings"].append(f"Gemini فشل في ترجمة النص ({type(e).__name__}: {e}) — تحوّلت إلى Google Translate.")
                text_engine = GoogleFree(client)
                job["engine"] = text_engine.name
                trs = await translate_texts_cached(text_engine, [p.text for p in with_text], req.lang)
            for p, t in zip(with_text, trs):
                p.text_tr = t

            urls = [u for p in posts for u in p.images] if (req.ocr and gemini) else []
            res = None
            if urls:
                fetch = account_fetch if job["source"] == "account" else web_fetch
                try:
                    res = await read_images_cached(gemini, fetch, urls, req.lang)
                except Exception as e:  # noqa: BLE001
                    job["warnings"].append(f"توقفت قراءة الصور: {e}")
                    gemini = None
            if res:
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
    except HTTPException as e:
        job["status"] = "error"
        job["error"] = e.detail
    except Exception as e:  # noqa: BLE001
        job["status"] = "error"
        job["error"] = str(e) or e.__class__.__name__
    job["updated"] = time.time()


@app.post("/api/jobs")
async def create_job(req: JobIn):
    try:
        channel = normalize_channel(req.channel)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if req.source == "account":
        check_admin(req.admin_password)
    if len(JOBS) >= MAX_JOBS:  # drop the oldest finished jobs
        for jid in sorted(JOBS, key=lambda j: JOBS[j]["updated"])[: len(JOBS) - MAX_JOBS + 1]:
            if JOBS[jid]["status"] in ("done", "error", "cancelled"):
                JOBS.pop(jid)
    jid = uuid.uuid4().hex[:12]
    job = {
        "id": jid, "channel": channel, "lang": req.lang, "status": "fetching", "engine": "", "source": "",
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


# ---------------------------------------------------------------- media (account mode)
@app.get("/api/media/{chat}/{mid}")
async def media(chat: str, mid: int):
    # only serve images of chats that someone already translated with the account
    if not any(j["channel"] == chat and j.get("source") == "account" for j in JOBS.values()):
        raise HTTPException(404)
    try:
        data = await ACCOUNT.media(normalize_channel(chat), mid)
    except Exception:  # noqa: BLE001
        data = None
    if not data:
        raise HTTPException(404)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


# ---------------------------------------------------------------- telegram login
class CodeIn(BaseModel):
    api_id: int
    api_hash: str
    phone: str


class SignIn(BaseModel):
    code: str = ""
    password: str = ""  # Telegram two-step password


@app.get("/api/tg/status")
async def tg_status():
    return {"admin_set": bool(ADMIN_PASSWORD), "ready": ACCOUNT.ready, "me": ACCOUNT.me}


@app.post("/api/tg/check")
async def tg_check(x_admin: str | None = Header(None)):
    check_admin(x_admin)
    return {"ok": True}


@app.post("/api/tg/send_code")
async def tg_send_code(body: CodeIn, x_admin: str | None = Header(None)):
    check_admin(x_admin)
    try:
        info = await ACCOUNT.send_code(body.api_id, body.api_hash.strip(), body.phone.strip())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"تعذر إرسال الكود: {e}")
    return {"ok": True} | info


@app.post("/api/tg/resend")
async def tg_resend(x_admin: str | None = Header(None)):
    check_admin(x_admin)
    try:
        info = await ACCOUNT.resend()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"تعذر إعادة الإرسال: {e}")
    return {"ok": True} | info


@app.post("/api/tg/sign_in")
async def tg_sign_in(body: SignIn, x_admin: str | None = Header(None)):
    check_admin(x_admin)
    try:
        packed = await ACCOUNT.sign_in(body.code, body.password)
    except RuntimeError as e:
        if str(e) == "NEED_2FA":
            return {"need_2fa": True}
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"فشل تسجيل الدخول: {e}")
    return {"ok": True, "me": ACCOUNT.me, "session": packed}


@app.post("/api/tg/logout")
async def tg_logout(x_admin: str | None = Header(None)):
    check_admin(x_admin)
    await ACCOUNT.logout()
    return {"ok": True}


@app.get("/api/export")
async def export_raw(channel: str, from_ts: str = "", after_id: int = 0, limit: int = 2000,
                     x_admin: str | None = Header(None)):
    """Untranslated messages of a chat read through the linked account (admin only), oldest first."""
    check_admin(x_admin)
    if not ACCOUNT.ready:
        raise HTTPException(400, "حساب تيليجرام غير مربوط.")
    try:
        name = normalize_channel(channel)
    except ValueError as e:
        raise HTTPException(400, str(e))
    start = datetime.fromisoformat(from_ts) if from_ts else None
    if start and start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    since = start.astimezone(timezone.utc).date() if start else None
    out, title = [], ""
    async for info, posts in ACCOUNT.iter_chat(name, None, since):
        title = info.title
        for p in posts:
            if p.id <= after_id:
                continue
            if start and datetime.fromisoformat(p.date) < start:
                continue
            out.append({"id": p.id, "date": p.date, "author": p.author, "text": p.text,
                        "photos": len(p.images), "video": p.has_video, "file": p.has_file, "url": p.url})
        if len(out) >= limit or any(p.id <= after_id for p in posts):
            break
    out.sort(key=lambda x: x["id"])
    return {"channel": name, "title": title, "count": len(out), "messages": out[:limit]}


@app.get("/api/export2")
async def export_raw2(channel: str, from_ts: str = "", to_ts: str = "", search: str = "", limit: int = 3000,
                      x_admin: str | None = Header(None)):
    """Fast raw export: optional time window and server-side search; oldest first (admin only)."""
    check_admin(x_admin)
    if not ACCOUNT.ready or not ACCOUNT.client:
        raise HTTPException(400, "حساب تيليجرام غير مربوط.")
    try:
        name = normalize_channel(channel)
    except ValueError as e:
        raise HTTPException(400, str(e))
    from telethon import utils as tl_utils

    def parse(v):
        d = datetime.fromisoformat(v)
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)

    start = parse(from_ts) if from_ts else None
    kw = {"offset_date": parse(to_ts)} if to_ts else {}
    entity = await ACCOUNT.client.get_entity(name)
    out = []
    async for m in ACCOUNT.client.iter_messages(entity, search=search or None, limit=limit, **kw):
        if start and m.date < start:
            break
        if m.action:
            continue
        s = m.sender
        out.append({"id": m.id, "date": m.date.isoformat(), "author": tl_utils.get_display_name(s) if s else "",
                    "text": m.message or "", "media": bool(m.media), "url": f"https://t.me/{name}/{m.id}"})
    out.reverse()
    return {"channel": name, "count": len(out), "messages": out}


@app.get("/api/config")
async def config():
    return {"server_has_gemini_key": bool(os.getenv("GEMINI_API_KEY")), "langs": LANGS}


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
