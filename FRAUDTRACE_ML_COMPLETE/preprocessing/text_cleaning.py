"""Text / URL normalisation shared by training and inference (must stay identical in both)."""
from __future__ import annotations
import html
import re
from urllib.parse import urlsplit

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_TAG_RE = re.compile(r"<[^>]{0,500}>")
_WS_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\d+")

# 2nd-level labels that usually sit under a 2-letter ccTLD (co.uk, com.br, ...)
_SLD = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"}


def normalize_url(url: str) -> str:
    """Canonical form used for features: unescape HTML, drop scheme, leading 'www.', default ports.

    The scheme and 'www.' are removed on purpose: in the ESDAUNG data 97% of legitimate URLs are
    https (vs 57% of phishing) and almost all legitimate hosts start with 'www.', which is a
    sampling artefact of how the data was collected, not a property of real-world phishing.
    """
    u = html.unescape(str(url)).strip()
    u = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", u)
    u = re.sub(r"^www\d?\.", "", u, flags=re.I)
    u = re.sub(r":(?:80|443)(?=/|$|\?)", "", u)
    return u


def url_host(url: str) -> str:
    u = html.unescape(str(url)).strip()
    if "://" not in u:
        u = "http://" + u
    try:
        return (urlsplit(u).hostname or "").lower()
    except ValueError:
        return ""


def registered_domain(url: str) -> str:
    """Cheap eTLD+1 approximation (no external PSL needed). Used only for grouped splitting."""
    host = url_host(url)
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return host
    if len(parts[-1]) == 2 and parts[-2] in _SLD:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def clean_text(text: str, max_chars: int = 20_000) -> str:
    """Normalise message text for TF-IDF models (URLs/emails/digits are abstracted)."""
    t = html.unescape(str(text))[:max_chars]
    t = _TAG_RE.sub(" ", t)
    t = _URL_RE.sub(" urltoken ", t)
    t = _EMAIL_RE.sub(" emailtoken ", t)
    t = _DIGITS_RE.sub("0", t)
    return _WS_RE.sub(" ", t).strip().lower()


def template_key(text: str, n: int = 120) -> str:
    """Near-duplicate key (campaign/template grouping) used to avoid train/test leakage."""
    return clean_text(text, 5_000)[:n]


def find_urls(text: str, limit: int = 20) -> list[str]:
    return _URL_RE.findall(str(text))[:limit]


# --- e-mail specific: strip corpus/format artefacts that identify the *source* of a mail, not its intent
_EMAIL_ARTEFACTS = re.compile(
    r"monkey\.org|jose@\S*|\bmonkey\b|charset\s*=\s*\"?[\w-]+\"?|\b(?:utf-?8|iso-8859-\d+|us-ascii|windows-125\d)\b|"
    r"content-(?:type|transfer-encoding|disposition)\s*:?|\btext/(?:html|plain)\b|multipart/\w+|"
    r"------?=_nextpart_\w+|\bnextpart\b|\b(?:quoted-printable|base64|7bit|8bit)\b|"
    r"\[[a-z0-9_-]{2,20}\]",   # mailing-list subject tags such as [SAtalk], [ILUG]
    re.I)


def clean_email_text(text: str, max_chars: int = 20_000) -> str:
    """clean_text + removal of MIME/charset tokens, mailing-list tags and the Nazario recipient domain."""
    t = _EMAIL_ARTEFACTS.sub(" ", html.unescape(str(text))[:max_chars])
    return clean_text(t, max_chars)
