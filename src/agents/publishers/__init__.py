"""
Platform publishers package & shared first-comment helpers.
"""

from __future__ import annotations

import html
import re
from typing import Optional

from src.agents.researcher import is_social_or_blocked_url

_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+", re.IGNORECASE)


def strip_social_urls(text: str | None) -> str:
    """Remove social/video URLs (Instagram/TikTok/YouTube/etc.) from a comment string."""
    raw = (text or "").strip()
    if not raw:
        return ""

    kept_lines: list[str] = []
    for line in raw.splitlines():
        urls = _URL_RE.findall(line)
        if not urls:
            kept_lines.append(line)
            continue
        cleaned_line = line
        for u in urls:
            if is_social_or_blocked_url(u):
                cleaned_line = cleaned_line.replace(u, "")
        cleaned_line = re.sub(r"\|\s*\|", "|", cleaned_line)
        cleaned_line = re.sub(r"\s{2,}", " ", cleaned_line).strip(" \t-|:")
        # Drop empty boilerplate label lines like "Original source / reference"
        lowered = cleaned_line.lower()
        if not cleaned_line or lowered in (
            "original source / reference",
            "original source",
            "source",
            "reference",
            "source url",
        ):
            continue
        kept_lines.append(cleaned_line)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()


def merge_official_url_into_first_comment(
    comment_text: Optional[str],
    official_url: Optional[str],
    extra_urls: Optional[list[str]] = None,
    org_or_product: Optional[str] = None,
) -> Optional[str]:
    """
    Ensure a generated first comment highlights the verified official company/product
    URL (and never an Instagram/TikTok/YouTube reel URL).
    """
    cleaned = strip_social_urls(comment_text)

    non_social_extras: list[str] = []
    for u in extra_urls or []:
        u_clean = str(u or "").strip()
        if (
            u_clean.startswith(("http://", "https://"))
            and not is_social_or_blocked_url(u_clean)
            and u_clean not in non_social_extras
            and (not cleaned or u_clean not in cleaned)
        ):
            non_social_extras.append(u_clean)

    off = str(official_url or "").strip()
    if off and off.startswith(("http://", "https://")) and not is_social_or_blocked_url(off):
        if off not in (cleaned or "") and off not in non_social_extras:
            non_social_extras.insert(0, off)

    if non_social_extras:
        label = (
            f"Official {org_or_product.strip()} page"
            if org_or_product and org_or_product.strip()
            else "Official product page"
        )
        link_block = f"{label}: " + " | ".join(non_social_extras)
        cleaned = f"{cleaned}\n\n{link_block}".strip() if cleaned else link_block

    return cleaned or None


def replace_link_in_first_comment(
    existing_comment: Optional[str],
    new_url: str,
    org_or_product: Optional[str] = None,
) -> str:
    """
    Replace existing URL(s) in a first comment with `new_url`, or append the link if none existed.
    """
    url = str(new_url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("Please provide a valid URL starting with http:// or https://")

    existing = (existing_comment or "").strip()
    if existing and _URL_RE.search(existing):
        replaced = False

        def _swap(match: re.Match) -> str:
            nonlocal replaced
            if not replaced:
                replaced = True
                return url
            return ""

        updated = _URL_RE.sub(_swap, existing)
        updated = re.sub(r"\|\s*(?=$|\n)", "", updated)
        updated = re.sub(r"[ \t]{2,}", " ", updated).strip()
        return updated

    label = (
        f"Official {org_or_product.strip()} page"
        if org_or_product and org_or_product.strip()
        else "Official product page"
    )
    return f"{existing}\n\n{label}: {url}".strip() if existing else f"{label}: {url}"


def format_comment_status_html_common(
    first_comment: Optional[str],
    posted: Optional[bool],
    error: Optional[str] = None,
    scheduled: bool = False,
) -> str:
    """Shared Telegram HTML status snippet for auto first-comment execution."""
    text = (first_comment or "").strip()
    if not text:
        return ""
    if scheduled and posted is None:
        return f"\n💬 <b>First comment queued</b> (will auto-post when live):\n<pre>{html.escape(text)}</pre>"
    if posted is None:
        return ""
    if posted:
        return "\n💬 First comment posted automatically."
    err_note = f" ({html.escape(error)})" if error else ""
    return (
        f"\n⚠️ <b>Auto first comment skipped</b>{err_note}\n"
        f"<b>Tap to copy first comment:</b>\n"
        f"<pre>{html.escape(text)}</pre>"
    )
