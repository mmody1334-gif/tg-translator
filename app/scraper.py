"""Read public Telegram channels from the web preview at https://t.me/s/<channel>.

No Telegram account or API key needed. Works for any public channel that
has the web preview enabled (most of them do).
"""
from __future__ import annotations

import re
from datetime import date, datetime
from dataclasses import dataclass, field, asdict
from typing import AsyncIterator

import httpx
from bs4 import BeautifulSoup, Tag

BASE = "https://t.me/s/"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
}
_BG_URL = re.compile(r"background-image:\s*url\(['\"]?(.*?)['\"]?\)")


@dataclass
class Post:
    id: int
    url: str
    date: str = ""
    text: str = ""
    images: list[str] = field(default_factory=list)
    has_video: bool = False
    has_file: bool = False
    author: str = ""
    # filled by the translator
    text_tr: str = ""
    images_tr: list[dict] = field(default_factory=list)  # [{url, text, text_tr}]

    def to_dict(self) -> dict:
        return asdict(self)


class NoPreview(ValueError):
    """The public web preview is not available (group, private, or preview disabled)."""


@dataclass
class ChannelInfo:
    username: str
    title: str = ""
    description: str = ""
    photo: str = ""
    subscribers: str = ""


def normalize_channel(raw: str) -> str:
    """Accepts @name, name, t.me/name, https://t.me/s/name, t.me/name/123 ..."""
    s = raw.strip()
    s = re.sub(r"^https?://", "", s)
    s = re.sub(r"^(www\.)?(t|telegram)\.(me|dog)/", "", s)
    s = s.lstrip("@")
    if s.startswith("s/"):
        s = s[2:]
    s = s.split("/")[0].split("?")[0]
    if not re.fullmatch(r"[A-Za-z0-9_]{4,64}", s):
        raise ValueError("رابط القناة غير صالح. مثال: https://t.me/durov")
    return s


def _text_of(node: Tag) -> str:
    for br in node.find_all("br"):
        br.replace_with("\n")
    return node.get_text().strip()


def _bg(tag: Tag) -> str | None:
    m = _BG_URL.search(tag.get("style", ""))
    return m.group(1) if m else None


def parse_page(html: str, username: str) -> tuple[ChannelInfo, list[Post]]:
    soup = BeautifulSoup(html, "html.parser")

    info = ChannelInfo(username=username)
    t = soup.select_one(".tgme_channel_info_header_title")
    if t:
        info.title = t.get_text(strip=True)
    d = soup.select_one(".tgme_channel_info_description")
    if d:
        info.description = _text_of(d)
    p = soup.select_one(".tgme_page_photo_image img")
    if p and p.get("src"):
        info.photo = p["src"]
    for c in soup.select(".tgme_channel_info_counter"):
        if "subscriber" in c.get_text():
            v = c.select_one(".counter_value")
            info.subscribers = v.get_text(strip=True) if v else ""

    posts: list[Post] = []
    for msg in soup.select(".tgme_widget_message[data-post]"):
        data_post = msg.get("data-post", "")
        try:
            pid = int(data_post.split("/")[-1])
        except ValueError:
            continue
        post = Post(id=pid, url=f"https://t.me/{data_post}")

        # main text (ignore the quoted text of a replied-to message)
        for node in msg.select(".tgme_widget_message_text"):
            if node.find_parent(class_="tgme_widget_message_reply"):
                continue
            post.text = _text_of(node)
            break

        for ph in msg.select(".tgme_widget_message_photo_wrap"):
            if ph.find_parent(class_="tgme_widget_message_reply"):
                continue
            u = _bg(ph)
            if u and u not in post.images:
                post.images.append(u)

        if msg.select_one(".tgme_widget_message_video_player, .tgme_widget_message_roundvideo_player"):
            post.has_video = True
        if msg.select_one(".tgme_widget_message_document"):
            post.has_file = True

        tm = msg.select_one(".tgme_widget_message_date time")
        if tm and tm.get("datetime"):
            post.date = tm["datetime"]

        if post.text or post.images or post.has_video or post.has_file:
            posts.append(post)

    return info, posts


async def iter_channel(
    username: str,
    max_posts: int | None = None,
    client: httpx.AsyncClient | None = None,
    since: date | None = None,
) -> AsyncIterator[tuple[ChannelInfo, list[Post]]]:
    """Yields pages from newest to oldest until the channel start, max_posts,
    or the first post older than `since` (nothing older is fetched or translated)."""
    own = client is None
    client = client or httpx.AsyncClient(headers=HEADERS, timeout=30, follow_redirects=True)
    try:
        before: int | None = None
        seen = 0
        while True:
            url = BASE + username + (f"?before={before}" if before else "")
            r = await client.get(url)
            if r.status_code != 200 or "/s/" not in str(r.url):
                if before is None:
                    raise NoPreview(_why_no_preview(r.text))
                break
            info, posts = parse_page(r.text, username)
            if before is None and not posts and not info.title:
                raise NoPreview(_why_no_preview(r.text))
            posts = [p for p in posts if before is None or p.id < before]
            if not posts:
                break
            posts.sort(key=lambda p: p.id, reverse=True)
            reached_since = False
            if since:
                kept = [p for p in posts if not p.date or _post_day(p) >= since]
                reached_since = len(kept) < len(posts)
                posts = kept
            if max_posts is not None and seen + len(posts) > max_posts:
                posts = posts[: max_posts - seen]
            seen += len(posts)
            if posts:
                yield info, posts
            if reached_since:
                break
            if max_posts is not None and seen >= max_posts:
                break
            new_before = min(p.id for p in posts) if posts else 0
            if new_before <= 1 or new_before == before:
                break
            before = new_before
    finally:
        if own:
            await client.aclose()


def _post_day(p: Post) -> date:
    try:
        return datetime.fromisoformat(p.date).date()
    except ValueError:
        return date.max


def _why_no_preview(html: str) -> str:
    if re.search(r"tgme_page_extra[^>]*>[^<]*\b(members|member)\b", html):
        return "group"
    if "tgme_page_title" in html:
        return "no_preview"
    return "not_found"
