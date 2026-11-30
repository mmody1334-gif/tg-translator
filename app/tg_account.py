"""Read groups / channels through a real Telegram account (Telethon).

Needed for public GROUPS and channels that turned off the web preview,
which t.me/s/ cannot show.

Login once from the page (⚙️ → حساب تيليجرام). The result is a single
TG_SESSION string; put it in Render's Environment so it survives restarts.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
from datetime import date, timezone
from pathlib import Path
from typing import AsyncIterator

from telethon import TelegramClient, utils
from telethon.errors import SessionPasswordNeededError
from telethon.tl.functions.auth import ResendCodeRequest
from telethon.tl import types as tlt
from telethon.sessions import StringSession
from telethon.tl.types import Channel, MessageMediaDocument, MessageMediaPhoto

from .scraper import ChannelInfo, Post

SESSION_FILE = Path(os.getenv("TG_SESSION_FILE", "tg_session.txt"))
MEDIA_DIR = Path(os.getenv("MEDIA_DIR", "media_cache"))
PAGE = 20
CONN = dict(connection_retries=3, retry_delay=2, timeout=15)


def _pack(api_id: int, api_hash: str, session: str) -> str:
    raw = json.dumps({"id": api_id, "hash": api_hash, "s": session})
    return base64.urlsafe_b64encode(raw.encode()).decode()


def _unpack(packed: str) -> tuple[int, str, str] | None:
    try:
        d = json.loads(base64.urlsafe_b64decode(packed.strip().encode()))
        return int(d["id"]), d["hash"], d["s"]
    except Exception:
        return None


class Account:
    def __init__(self) -> None:
        self.client: TelegramClient | None = None
        self.api_id = 0
        self.api_hash = ""
        self._pending: dict = {}  # phone, phone_code_hash, temp client
        self.me = ""

    # ------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        packed = os.getenv("TG_SESSION", "") or (SESSION_FILE.read_text() if SESSION_FILE.exists() else "")
        creds = _unpack(packed) if packed else None
        if not creds:
            return
        self.api_id, self.api_hash, s = creds
        client = TelegramClient(StringSession(s), self.api_id, self.api_hash, **CONN)
        await asyncio.wait_for(client.connect(), 40)
        if await client.is_user_authorized():
            self.client = client
            me = await client.get_me()
            self.me = (me.first_name or "") + (f" (@{me.username})" if me.username else "")
        else:
            await client.disconnect()

    @property
    def ready(self) -> bool:
        return self.client is not None

    # ------------------------------------------------------------ login
    async def send_code(self, api_id: int, api_hash: str, phone: str) -> dict:
        if self._pending.get("client"):
            await self._pending["client"].disconnect()
        client = TelegramClient(StringSession(), api_id, api_hash, **CONN)
        try:
            await asyncio.wait_for(client.connect(), 40)
            sent = await asyncio.wait_for(client.send_code_request(phone), 40)
        except asyncio.TimeoutError:
            await client.disconnect()
            raise RuntimeError("ما قدر السيرفر يتصل بتيليجرام. جرّب مرة ثانية.")
        self._pending = {"client": client, "phone": phone, "hash": sent.phone_code_hash,
                         "api_id": api_id, "api_hash": api_hash}
        return describe_sent(sent)

    async def resend(self) -> dict:
        p = self._pending
        if not p:
            raise RuntimeError("اطلب الكود أولًا.")
        sent = await p["client"](ResendCodeRequest(p["phone"], p["hash"]))
        p["hash"] = sent.phone_code_hash
        return describe_sent(sent)

    async def sign_in(self, code: str, password: str = "") -> str:
        p = self._pending
        if not p:
            raise RuntimeError("اطلب الكود أولًا.")
        client: TelegramClient = p["client"]
        try:
            if not p.get("need_2fa"):
                await client.sign_in(p["phone"], code.strip(), phone_code_hash=p["hash"])
        except SessionPasswordNeededError:
            p["need_2fa"] = True
            if not password:
                raise RuntimeError("NEED_2FA")
        if p.get("need_2fa"):
            if not password:
                raise RuntimeError("NEED_2FA")
            await client.sign_in(password=password)
        packed = _pack(p["api_id"], p["api_hash"], client.session.save())
        SESSION_FILE.write_text(packed)
        if self.client:
            await self.client.disconnect()
        self.client, self.api_id, self.api_hash = client, p["api_id"], p["api_hash"]
        me = await client.get_me()
        self.me = (me.first_name or "") + (f" (@{me.username})" if me.username else "")
        self._pending = {}
        return packed

    async def logout(self) -> None:
        if self.client:
            try:
                await self.client.log_out()
            finally:
                self.client = None
        SESSION_FILE.unlink(missing_ok=True)
        self.me = ""

    # ------------------------------------------------------------ reading
    async def iter_chat(
        self, username: str, max_posts: int | None, since: date | None
    ) -> AsyncIterator[tuple[ChannelInfo, list[Post]]]:
        assert self.client
        entity = await self.client.get_entity(username)
        info = ChannelInfo(username=username, title=utils.get_display_name(entity))
        if isinstance(entity, Channel) and entity.participants_count:
            info.subscribers = f"{entity.participants_count:,}"

        page: list[Post] = []
        albums: dict[int, Post] = {}
        names: dict[int, str] = {}
        count = 0
        async for m in self.client.iter_messages(entity):
            if since and m.date.astimezone(timezone.utc).date() < since:
                break
            if m.action:  # joins, pins, etc.
                continue
            is_photo = isinstance(m.media, MessageMediaPhoto)
            img = f"/api/media/{username}/{m.id}" if is_photo else None

            if m.grouped_id and m.grouped_id in albums:  # another item of an album
                post = albums[m.grouped_id]
                if img:
                    post.images.insert(0, img)
                if m.message and not post.text:
                    post.text = m.message
                continue

            post = Post(id=m.id, url=f"https://t.me/{username}/{m.id}", date=m.date.isoformat(), text=m.message or "")
            if img:
                post.images.append(img)
            if isinstance(m.media, MessageMediaDocument):
                mime = getattr(m.media.document, "mime_type", "") or ""
                post.has_video = mime.startswith("video")
                post.has_file = not post.has_video
            if m.sender_id and not getattr(m, "post", False):  # group message: show who wrote it
                if m.sender_id not in names:
                    try:
                        names[m.sender_id] = utils.get_display_name(await m.get_sender())
                    except Exception:
                        names[m.sender_id] = ""
                post.author = names[m.sender_id]
            if not (post.text or post.images or post.has_video or post.has_file):
                continue
            if m.grouped_id:
                albums[m.grouped_id] = post
            page.append(post)
            count += 1
            if len(page) >= PAGE:
                yield info, page
                page, albums = [], {}
            if max_posts and count >= max_posts:
                break
        if page:
            yield info, page

    async def media(self, username: str, msg_id: int) -> bytes | None:
        MEDIA_DIR.mkdir(exist_ok=True)
        f = MEDIA_DIR / f"{username}_{msg_id}.jpg"
        if f.exists():
            return f.read_bytes()
        if not self.client:
            return None
        m = await self.client.get_messages(username, ids=msg_id)
        if not m or not isinstance(m.media, MessageMediaPhoto):
            return None
        data = await self.client.download_media(m, file=bytes)
        if data:
            f.write_bytes(data)
        return data


def _where(t) -> str:
    if t is None:
        return ""
    if isinstance(t, tlt.auth.CodeTypeSms):
        return "رسالة SMS"
    if isinstance(t, (tlt.auth.CodeTypeCall, tlt.auth.CodeTypeFlashCall, tlt.auth.CodeTypeMissedCall)):
        return "مكالمة"
    if isinstance(t, tlt.auth.CodeTypeFragmentSms):
        return "Fragment"
    if isinstance(t, tlt.auth.SentCodeTypeApp):
        return "في تطبيق تيليجرام: محادثة «Telegram» الموثقة (على أي جهاز مسجل فيه حسابك)"
    if isinstance(t, (tlt.auth.SentCodeTypeSms, tlt.auth.SentCodeTypeFirebaseSms)):
        return "رسالة SMS على رقمك"
    if isinstance(t, tlt.auth.SentCodeTypeEmailCode):
        return f"على إيميلك ({getattr(t, 'email_pattern', '')})"
    if isinstance(t, tlt.auth.SentCodeTypeSetUpEmailRequired):
        return "تيليجرام يطلب ربط إيميل بالحساب أولًا — اربط إيميل من إعدادات تيليجرام ← الخصوصية والأمان ← إيميل الدخول، ثم أعد المحاولة"
    if isinstance(t, tlt.auth.SentCodeTypeFragmentSms):
        return "عبر Fragment (رقم مجهول)"
    if isinstance(t, (tlt.auth.SentCodeTypeCall, tlt.auth.SentCodeTypeFlashCall, tlt.auth.SentCodeTypeMissedCall)):
        return "مكالمة على رقمك — الكود هو آخر أرقام الرقم المتصل أو يُقال في المكالمة"
    return t.__class__.__name__


def describe_sent(sent) -> dict:
    return {"where": _where(sent.type), "next": _where(getattr(sent, "next_type", None)),
            "timeout": getattr(sent, "timeout", None)}


ACCOUNT = Account()
