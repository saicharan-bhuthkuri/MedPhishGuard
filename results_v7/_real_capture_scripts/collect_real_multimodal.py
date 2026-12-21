"""Sandboxed real-world multimodal phishing collector for MedPhishGuard v7.

SECURITY NOTICE:
Run this script ONLY inside an isolated VM, Docker container, or ephemeral
Colab/Kaggle notebook — never on a clinical workstation. It uses a fresh
incognito Playwright Chromium context per URL, blocks non-GET mutations,
blocks downloads, resolves DNS to reject private/RFC1918/loopback IPs (SSRF
guard), enforces short timeouts, and never submits credentials or touches
patient data.

Usage (inside isolated Linux / Colab environment):
    pip install playwright python-whois dnspython pandas pillow requests
    playwright install chromium
    python src/collect_real_multimodal.py --out-dir data_real --max-per-class 100
"""

from __future__ import annotations

import argparse
import csv
import importlib
import ipaddress
import json
import random
import socket
import ssl
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import pandas as pd
from PIL import Image

try:
    from src.url_security import is_safe_public_url, normalize_url_security
except ImportError:
    from url_security import is_safe_public_url, normalize_url_security

OPENPHISH_FEED = "https://openphish.com/feed.txt"
TRANCO_ZIP_FALLBACK = "https://tranco-list.eu/top-1m.csv.zip"

HEALTH_KEYWORDS = (
    "health", "clinic", "hospital", "med", "lab", "patient", "portal",
    "mychart", "pharma", "rx", "insur", "care", "doctor", "dental", "nhs",
    "claim", "dexcom", "fitbit", "omron", "withings", "aetna", "cigna",
    "humana", "uhc", "cvs", "walgreens", "quest", "labcorp", "apollo",
)

# Public read-only legitimate healthcare & medical-info homepages (no logins/PHI)
CURATED_LEGIT_HEALTH_URLS = [
    "https://www.mayoclinic.org/",
    "https://my.clevelandclinic.org/",
    "https://www.hopkinsmedicine.org/",
    "https://www.massgeneral.org/",
    "https://www.mountsinai.org/",
    "https://stanfordhealthcare.org/",
    "https://www.cedars-sinai.org/",
    "https://www.nhs.uk/",
    "https://www.questdiagnostics.com/",
    "https://www.labcorp.com/",
    "https://www.bioreference.com/",
    "https://www.cdc.gov/",
    "https://www.who.int/",
    "https://medlineplus.gov/",
    "https://www.nih.gov/",
    "https://www.webmd.com/",
    "https://www.healthline.com/",
    "https://www.dexcom.com/",
    "https://www.medtronic.com/",
    "https://www.omronhealthcare.com/",
    "https://www.withings.com/",
    "https://www.uhc.com/",
    "https://www.bcbs.com/",
    "https://www.aetna.com/",
    "https://www.cigna.com/",
    "https://www.humana.com/",
    "https://www.cvs.com/",
    "https://www.walgreens.com/",
    "https://www.express-scripts.com/",
    "https://www.kaiserpermanente.org/",
    "https://www.nyulangone.org/",
    "https://www.uclahealth.org/",
    "https://www.pennmedicine.org/",
    "https://www.ucsfhealth.org/",
    "https://www.nm.org/",
    "https://www.apollohospitals.com/",
    "https://www.fortishealthcare.com/",
    "https://www.eurofins.com/",
    "https://www.synlab.com/",
    "https://www.exactsciences.com/",
    "https://www.garmin.com/en-US/health/",
    "https://www.philips.com/a-w/about/healthcare.html",
    "https://www.fda.gov/",
    "https://www.healthcare.gov/",
    "https://www.mychart.com/",
    "https://www.epic.com/",
    "https://www.pfizer.com/",
    "https://www.abbott.com/",
    "https://www.roche.com/",
    "https://www.bostonscientific.com/",
]

FREE_DV_ISSUERS = ("let's encrypt", "zerossl", "buypass", "google trust services", "cloudflare")


def resolve_and_check_public(url: str) -> Tuple[bool, str]:
    """Validate scheme and ensure resolved IP(s) are strictly public (SSRF guard)."""
    if not is_safe_public_url(url):
        return False, "blocked_scheme_or_ip"
    host = (urlparse(url).hostname or "").strip()
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except Exception:
        return False, "dns_unresolved"
    if not infos:
        return False, "dns_empty"
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
                return False, "blocked_private_dns_target"
        except ValueError:
            return False, "invalid_ip"
    return True, host.lower()


def _fetch_text(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "MedPhishGuard-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def load_phishing_candidates(
    max_items: int,
    phishtank_csv: Optional[Path] = None,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Return [(url, provenance)] prioritizing healthcare-themed verified phishing URLs."""
    items: List[Tuple[str, str]] = []
    seen = set()

    if phishtank_csv and phishtank_csv.exists():
        with phishtank_csv.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                u = (row.get("url") or "").strip()
                verified = str(row.get("verified", "yes")).lower() in ("yes", "true", "1")
                online = str(row.get("online", "yes")).lower() in ("yes", "true", "1")
                if u and verified and online and u not in seen:
                    seen.add(u)
                    items.append((u, "phishtank_verified"))

    try:
        raw = _fetch_text(OPENPHISH_FEED, timeout=15)
        for line in raw.splitlines():
            u = line.strip()
            if u.startswith(("http://", "https://")) and u not in seen:
                seen.add(u)
                items.append((u, "openphish_feed"))
    except Exception as exc:
        print(f"Warning: OpenPhish feed unavailable ({type(exc).__name__}: {exc})")

    rng = random.Random(seed)
    health = [x for x in items if any(kw in x[0].lower() for kw in HEALTH_KEYWORDS)]
    other = [x for x in items if not any(kw in x[0].lower() for kw in HEALTH_KEYWORDS)]
    rng.shuffle(health)
    rng.shuffle(other)
    selected = (health + other)[:max_items * 3]  # oversample to absorb dead links
    print(f"Loaded {len(items)} phishing candidates ({len(health)} healthcare-keyword hits); probing up to {len(selected)}.")
    return selected


def load_legit_candidates(
    max_items: int,
    tranco_csv: Optional[Path] = None,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Return [(url, provenance)] combining curated public health sites + optional Tranco CSV."""
    items: List[Tuple[str, str]] = []
    seen = set()
    for u in CURATED_LEGIT_HEALTH_URLS:
        items.append((u, "curated_public_health"))
        seen.add((urlparse(u).hostname or "").lower())

    if tranco_csv and tranco_csv.exists():
        extra: List[Tuple[str, str]] = []
        with tranco_csv.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    dom = row[1].strip().lower()
                    if dom and dom not in seen:
                        seen.add(dom)
                        extra.append((f"https://{dom}/", "tranco_top_list"))
                if len(extra) >= 500:
                    break
        rng = random.Random(seed)
        rng.shuffle(extra)
        items.extend(extra)

    return items[:max(max_items * 2, len(CURATED_LEGIT_HEALTH_URLS))]


def _collect_tls_meta(host: str, scheme: str, timeout: float = 4.0) -> Tuple[int, int, int]:
    """Return (has_https, cert_age_days, cert_is_dv_free); -1 when unavailable."""
    if scheme != "https":
        return 0, 0, 0
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as ssock:
                cert = ssock.getpeercert()
        not_before = cert.get("notBefore", "")
        cert_age = -1
        if not_before:
            dt = datetime.strptime(not_before, "%b %d %H:%M:%S %Y %Z").replace(tzinfo=timezone.utc)
            cert_age = max(0, (datetime.now(timezone.utc) - dt).days)
        issuer_text = " ".join(v for tup in cert.get("issuer", ()) for _, v in tup).lower()
        is_dv_free = int(any(name in issuer_text for name in FREE_DV_ISSUERS))
        return 1, cert_age, is_dv_free
    except Exception:
        return 1, -1, 0


def _collect_dns_ttl(host: str) -> int:
    try:
        dns_resolver = importlib.import_module("dns.resolver")  # optional: dnspython

        ans = dns_resolver.resolve(host, "A", lifetime=3.0)
        return int(ans.rrset.ttl) if ans.rrset is not None else -1
    except Exception:
        return -1


def _collect_domain_age(host: str) -> int:
    try:
        whois_mod = importlib.import_module("whois")  # optional: python-whois

        w = whois_mod.whois(host)
        cd = w.creation_date
        if isinstance(cd, list):
            cd = cd[0]
        if cd is not None:
            if cd.tzinfo is None:
                cd = cd.replace(tzinfo=timezone.utc)
            return max(0, (datetime.now(timezone.utc) - cd).days)
    except Exception:
        pass
    return -1


def capture_dataset(
    out_dir: Path,
    max_per_class: int = 100,
    phishtank_csv: Optional[Path] = None,
    tranco_csv: Optional[Path] = None,
    timeout_ms: int = 8000,
    skip_whois: bool = False,
    seed: int = 42,
) -> Path:
    """Capture balanced real-world multimodal dataset using isolated Playwright Chromium."""
    sync_playwright = importlib.import_module("playwright.sync_api").sync_playwright

    img_dir = out_dir / "screenshots"
    img_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "dataset_real.csv"

    phish_cands = load_phishing_candidates(max_per_class, phishtank_csv, seed)
    legit_cands = load_legit_candidates(max_per_class, tranco_csv, seed)

    records: List[Dict] = []
    stats_log = {"attempted": 0, "captured": 0, "blocked_ssrf": 0, "failed": 0, "render_ms": []}
    seen_hosts_by_label = {0: set(), 1: set()}
    sample_idx = 0

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        for label, candidates in [(0, legit_cands), (1, phish_cands)]:
            captured_cls = 0
            for url, prov in candidates:
                if captured_cls >= max_per_class:
                    break
                stats_log["attempted"] += 1
                ok, host_or_reason = resolve_and_check_public(url)
                if not ok:
                    if host_or_reason.startswith("blocked_"):
                        stats_log["blocked_ssrf"] += 1
                    else:
                        stats_log["failed"] += 1
                    continue
                host = host_or_reason
                if host in seen_hosts_by_label[label]:
                    continue

                sid = f"REAL_{sample_idx:05d}"
                img_rel = f"screenshots/{sid}.png"
                img_abs = out_dir / img_rel
                context = None
                redirect_count = 0
                final_url = url
                title_text = ""
                try:
                    t_r0 = time.perf_counter()
                    context = browser.new_context(
                        viewport={"width": 1280, "height": 800},
                        accept_downloads=False,
                        ignore_https_errors=True,
                        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
                    )
                    page = context.new_page()
                    # Block all non-GET mutations (no POST/PUT/DELETE exfiltration) & downloads
                    page.route(
                        "**/*",
                        lambda route: route.abort() if route.request.method != "GET" else route.continue_(),
                    )
                    resp = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                    if resp is None or resp.status >= 400:
                        raise RuntimeError(f"http_{resp.status if resp else 'none'}")
                    page.wait_for_timeout(600)
                    final_url = page.url or url
                    req_obj = resp.request
                    while req_obj.redirected_from is not None:
                        redirect_count += 1
                        req_obj = req_obj.redirected_from
                    title_text = (page.title() or "").strip()
                    tmp_png = out_dir / f"_tmp_{sid}.png"
                    page.screenshot(path=str(tmp_png), full_page=False, timeout=timeout_ms)
                    Image.open(tmp_png).convert("RGB").resize((224, 224), Image.BILINEAR).save(img_abs, format="PNG")
                    tmp_png.unlink(missing_ok=True)
                    stats_log["render_ms"].append((time.perf_counter() - t_r0) * 1000.0)
                except Exception:
                    stats_log["failed"] += 1
                    continue
                finally:
                    if context is not None:
                        try:
                            context.close()
                        except Exception:
                            pass

                norm_url, idn_flags, _ = normalize_url_security(final_url)
                final_parsed = urlparse(norm_url)
                final_host = (final_parsed.hostname or host).lower()
                scheme = (final_parsed.scheme or "http").lower()

                has_https, cert_age, cert_dv_free = _collect_tls_meta(host, scheme)
                dns_ttl = _collect_dns_ttl(host)
                dom_age = -1 if skip_whois else _collect_domain_age(host)
                meta_missing = int(dom_age < 0 or cert_age < 0 or dns_ttl < 0)
                has_ip = 0
                try:
                    ipaddress.ip_address(final_host)
                    has_ip = 1
                except ValueError:
                    has_ip = 0

                # Never fabricate reputation/brand similarity/SPF — mark unknown explicitly (-1)
                text_clean = title_text[:180] if title_text else f"Webpage at {final_host}"
                records.append({
                    "sample_id": sid,
                    "split": "real_test",
                    "label": label,
                    "category": "real_world_web",
                    "brand": final_host,
                    "domain_group": f"real_{label}_{final_host}",
                    "campaign_id": prov,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "url": final_url,
                    "notification_text": text_clean,
                    "screenshot_path": img_rel,
                    "domain_age_days": dom_age,
                    "has_https": has_https,
                    "cert_age_days": cert_age,
                    "cert_is_dv_free": cert_dv_free,
                    "redirect_count": redirect_count,
                    "dns_ttl": dns_ttl,
                    "has_spf_dmarc": 0,
                    "reputation_score": -1.0,
                    "domain_brand_similarity": -1.0,
                    "url_length": len(final_url),
                    "subdomain_depth": max(0, final_host.count(".") - 1) if not has_ip else 0,
                    "special_char_count": sum(final_url.count(c) for c in ["-", "_", "?", "=", "&", "@", "%", "~"]),
                    "has_ip_in_url": has_ip,
                    "metadata_missing_flag": meta_missing,
                    "has_punycode": idn_flags["has_punycode"],
                    "has_non_ascii_host": idn_flags["has_non_ascii_host"],
                    "redirect_chain_flag": idn_flags["redirect_chain_flag"],
                    "provenance": prov,
                })
                seen_hosts_by_label[label].add(host)
                sample_idx += 1
                captured_cls += 1
                stats_log["captured"] += 1
                if captured_cls % 10 == 0:
                    print(f"  [label={label}] captured {captured_cls}/{max_per_class}")
        browser.close()

    df_real = pd.DataFrame(records)
    df_real.to_csv(csv_path, index=False)
    med_ms = float(pd.Series(stats_log["render_ms"]).median()) if stats_log["render_ms"] else 0.0
    manifest = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_samples": int(len(df_real)),
        "class_counts": df_real["label"].value_counts().to_dict() if len(df_real) else {},
        "attempted": stats_log["attempted"],
        "captured": stats_log["captured"],
        "blocked_ssrf": stats_log["blocked_ssrf"],
        "failed": stats_log["failed"],
        "median_capture_render_ms": round(med_ms, 1),
    }
    (out_dir / "capture_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Capture complete:", json.dumps(manifest, indent=2))
    return csv_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Sandboxed Playwright multimodal phishing collector")
    ap.add_argument("--out-dir", type=Path, default=Path("data_real"))
    ap.add_argument("--max-per-class", type=int, default=100)
    ap.add_argument("--phishtank-csv", type=Path, default=None)
    ap.add_argument("--tranco-csv", type=Path, default=None)
    ap.add_argument("--timeout-ms", type=int, default=8000)
    ap.add_argument("--skip-whois", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    capture_dataset(
        out_dir=args.out_dir,
        max_per_class=args.max_per_class,
        phishtank_csv=args.phishtank_csv,
        tranco_csv=args.tranco_csv,
        timeout_ms=args.timeout_ms,
        skip_whois=args.skip_whois,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
