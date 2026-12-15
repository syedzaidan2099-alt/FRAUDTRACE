"""Transparent lexical observations about a URL (used as *supporting evidence*, not as a verdict)."""
from __future__ import annotations
import ipaddress
import re
from urllib.parse import urlsplit

from preprocessing.text_cleaning import url_host, registered_domain

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly",
              "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy", "bl.ink"}
FREE_HOSTING = {"000webhostapp.com", "appspot.com", "firebaseapp.com", "web.app", "duckdns.org",
                "weebly.com", "wixsite.com", "blogspot.com", "github.io", "netlify.app",
                "herokuapp.com", "glitch.me", "godaddysites.com", "sharepoint.com", "forms.gle",
                "workers.dev", "pages.dev", "vercel.app"}
SUSPICIOUS_TLDS = {"zip", "mov", "top", "xyz", "tk", "ml", "ga", "cf", "gq", "click", "country",
                   "work", "support", "rest", "icu", "cyou", "buzz"}
KEYWORDS = ("login", "signin", "sign-in", "verify", "verification", "account", "update", "secure",
            "banking", "password", "confirm", "wallet", "suspend", "unlock", "billing", "invoice",
            "paypal", "apple", "microsoft", "office365", "amazon", "netflix", "upi", "kyc")


def url_observations(url: str) -> list[str]:
    """Human-readable, factual observations. These are hints, each is weak evidence on its own."""
    obs: list[str] = []
    raw = str(url).strip()
    host = url_host(raw)
    reg = registered_domain(raw)
    if not host:
        return ["Could not parse a hostname from the input"]
    try:
        ipaddress.ip_address(host.strip("[]"))
        obs.append("Host is a raw IP address instead of a domain name")
    except ValueError:
        pass
    if reg in SHORTENERS:
        obs.append(f"Uses a link-shortening service ({reg}); the final destination is hidden")
    if reg in FREE_HOSTING or any(host.endswith("." + h) for h in FREE_HOSTING):
        obs.append(f"Hosted on a free/shared hosting or form platform ({reg}); common for both "
                   "phishing and legitimate content")
    if "@" in raw.split("?")[0].split("//", 1)[-1].split("/")[0]:
        obs.append("Contains '@' in the authority part (can disguise the real host)")
    if host.startswith("xn--") or ".xn--" in host:
        obs.append("Punycode (internationalised) domain; can be used for look-alike domains")
    labels = host.split(".")
    if len(labels) >= 5:
        obs.append(f"Unusually many subdomain levels ({len(labels)} labels)")
    if labels[-1] in SUSPICIOUS_TLDS:
        obs.append(f"Top-level domain '.{labels[-1]}' is frequently abused (not malicious by itself)")
    if host.count("-") >= 3:
        obs.append("Hostname contains several hyphens")
    if len(raw) > 100:
        obs.append(f"Long URL ({len(raw)} characters)")
    kws = [k for k in KEYWORDS if k in raw.lower()]
    if kws:
        obs.append("Contains credential/finance related words: " + ", ".join(kws[:6]))
    if raw.lower().startswith("http://"):
        obs.append("Uses unencrypted HTTP")
    if re.search(r"%[0-9a-fA-F]{2}.*%[0-9a-fA-F]{2}.*%[0-9a-fA-F]{2}", raw):
        obs.append("Heavy percent-encoding in the URL")
    return obs
