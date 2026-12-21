"""URL security normalization, IDN/punycode decoding, and SSRF validation.

Pure Python stdlib module used by both the local pipeline, the sandboxed
real-world collector, and MedPhishGuard v7.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from typing import Dict, Tuple
from urllib.parse import parse_qsl, unquote, urlparse

# Common Cyrillic / Greek / Latin visual confusables (UTS #39 subset)
CONFUSABLE_MAP = str.maketrans({
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u0456": "i",  # і
    "\u0455": "s",  # ѕ
    "\u0458": "j",  # ј
    "\u043a": "k",  # к
    "\u043c": "m",  # м
    "\u0442": "t",  # т
    "\u0432": "b",  # в
    "\u043d": "h",  # н
    "\u04cf": "l",  # ӏ
    # Cyrillic uppercase
    "\u0410": "a",
    "\u0412": "b",
    "\u0415": "e",
    "\u041a": "k",
    "\u041c": "m",
    "\u041d": "h",
    "\u041e": "o",
    "\u0420": "p",
    "\u0421": "c",
    "\u0422": "t",
    "\u0425": "x",
    "\u0406": "i",
    "\u0405": "s",
    "\u0408": "j",
    # Greek lowercase / uppercase
    "\u03b1": "a",  # α
    "\u03bf": "o",  # ο
    "\u03b5": "e",  # ε
    "\u03b9": "i",  # ι
    "\u03c1": "p",  # ρ
    "\u03bd": "v",  # ν
    "\u03ba": "k",  # κ
    "\u03c4": "t",  # τ
    "\u03bc": "u",  # μ
    "\u0391": "a",
    "\u0392": "b",
    "\u0395": "e",
    "\u0397": "h",
    "\u0399": "i",
    "\u039a": "k",
    "\u039c": "m",
    "\u039d": "n",
    "\u039f": "o",
    "\u03a1": "p",
    "\u03a4": "t",
    "\u03a7": "x",
    # Fullwidth / typographic dashes & dots
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u3002": ".",
    "\uff0e": ".",
    "\uff61": ".",
})

_REDIRECT_KEYS = frozenset({
    "redirect", "redirect_uri", "redirect_url", "url", "next", "return",
    "return_to", "returnurl", "continue", "goto", "target", "dest",
    "destination", "cb", "callback", "r", "u", "redir",
})

_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_GREEK_RE = re.compile(r"[\u0370-\u03ff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _split_url_loose(url: str) -> Tuple[str, str, str, str, str]:
    """Return (scheme, raw_host, port, path, query) without failing on IDN/malformed strings."""
    s = (url or "").strip()
    if "://" in s:
        scheme, rest = s.split("://", 1)
        scheme = scheme.lower()
    else:
        scheme, rest = "https", s
    if "?" in rest:
        before_q, query = rest.split("?", 1)
    else:
        before_q, query = rest, ""
    if "#" in query:
        query = query.split("#", 1)[0]
    if "/" in before_q:
        authority, path = before_q.split("/", 1)
        path = "/" + path
    else:
        authority, path = before_q, ""
    if "@" in authority:
        authority = authority.rsplit("@", 1)[-1]
    if authority.startswith("[") and "]" in authority:
        host, tail = authority.split("]", 1)
        host = host + "]"
        port = tail[1:] if tail.startswith(":") else ""
    elif ":" in authority:
        host, port = authority.rsplit(":", 1)
    else:
        host, port = authority, ""
    return scheme, host, port, path, query


def _decode_punycode_label(label: str) -> Tuple[str, bool]:
    """Safely decode an xn-- IDNA label; return (decoded_label, was_punycode)."""
    low = label.lower()
    if not low.startswith("xn--"):
        return label, False
    try:
        decoded = low.encode("ascii").decode("idna")
        return decoded, True
    except Exception:
        # Malformed/synthetic punycode label like xn--mayoclinic-9qa: strip wrapper safely
        stripped = low[4:]
        stripped = re.sub(r"-[0-9a-z]{2,4}$", "", stripped)
        return stripped or low, True


def _detect_redirect_chain(url: str, query: str) -> int:
    """Return 1 when URL embeds an open-redirect / nested URL target."""
    if not query:
        return 0
    q_dec = unquote(query).lower()
    if "http://" in q_dec or "https://" in q_dec or "%3a%2f%2f" in query.lower():
        return 1
    for k, v in parse_qsl(query, keep_blank_values=True):
        kl = k.lower()
        vl = unquote(v).lower()
        if kl in _REDIRECT_KEYS and ("://" in vl or vl.startswith("//") or "." in vl and "/" in vl):
            return 1
    # Path/query containing repeated nested schemes
    if url.lower().count("://") > 1:
        return 1
    return 0


def normalize_url_security(url: str) -> Tuple[str, Dict[str, int], str]:
    """Normalize URL via NFKC, punycode decoding, and confusable folding.

    Returns:
        normalized_url: ASCII-normalized URL string safe for tokenizers & lexical scoring.
        flags: dict with binary ints: has_punycode, has_non_ascii_host,
               redirect_chain_flag, mixed_script_host.
        flag_tag: space-separated active flag names (empty string for clean URLs).
    """
    raw = (url or "").strip()
    scheme, raw_host, port, path, query = _split_url_loose(raw)

    # Raw flags BEFORE normalization
    has_non_ascii_host = int(any(ord(ch) > 127 for ch in raw_host))
    has_punycode = int("xn--" in raw_host.lower())

    nfkc_host = unicodedata.normalize("NFKC", raw_host)
    if any(ord(ch) > 127 for ch in nfkc_host):
        has_non_ascii_host = 1

    decoded_labels = []
    for lbl in nfkc_host.split("."):
        dec, was_pc = _decode_punycode_label(lbl)
        if was_pc:
            has_punycode = 1
        decoded_labels.append(dec)
    dec_host = ".".join(decoded_labels)

    has_latin = bool(_LATIN_RE.search(dec_host))
    has_nonlatin = bool(_CYRILLIC_RE.search(dec_host) or _GREEK_RE.search(dec_host))
    mixed_script_host = int(has_latin and has_nonlatin)
    if has_nonlatin:
        has_non_ascii_host = 1

    # Fold Cyrillic/Greek confusables, strip combining marks & non-ASCII symbol noise
    folded_host = unicodedata.normalize("NFKC", dec_host).translate(CONFUSABLE_MAP)
    folded_host = "".join(
        c for c in unicodedata.normalize("NFKD", folded_host)
        if not unicodedata.combining(c) and (c.isascii() and (c.isalnum() or c in ".-"))
    ).lower()

    norm_path = unicodedata.normalize("NFKC", path).translate(CONFUSABLE_MAP)
    norm_query = unicodedata.normalize("NFKC", query)
    redirect_chain_flag = _detect_redirect_chain(raw, norm_query)

    port_part = f":{port}" if port else ""
    q_part = f"?{norm_query}" if norm_query else ""
    norm_url = f"{scheme}://{folded_host}{port_part}{norm_path}{q_part}"

    flags = {
        "has_punycode": has_punycode,
        "has_non_ascii_host": has_non_ascii_host,
        "redirect_chain_flag": redirect_chain_flag,
        "mixed_script_host": mixed_script_host,
    }
    active = [k.replace("has_", "").replace("_flag", "") for k, v in flags.items() if v]
    return norm_url, flags, " ".join(active)


def format_url_text_for_tinybert(url: str, text: str) -> str:
    """Format normalized URL + text for TinyBERT, appending security tags only when triggered."""
    norm_url, _, tag = normalize_url_security(url)
    base = f"URL: {norm_url} [SEP] Text: {text}"
    if tag:
        return f"{base} [SEP] URL_FLAGS: {tag}"
    return base


def is_safe_public_url(url: str) -> bool:
    """SSRF safety guard for sandboxed live captures (blocks private/loopback/non-http URLs)."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        return False
    try:
        ip = ipaddress.ip_address(host)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)
    except ValueError:
        return True
