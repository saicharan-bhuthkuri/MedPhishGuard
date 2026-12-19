"""
Dataset generator and splitter for MedPhishGuard experiments.

Generates a reproducible, domain-separated, and chronologically partitioned
multimodal healthcare phishing dataset with:
  1. URL + notification text (U)
  2. Rendered 224x224 RGB webpage screenshots (V)
  3. Domain-security metadata with explicit missingness encoding (M)

All samples are clearly labeled with provenance, category, domain_group,
campaign_id, timestamp, and split (train / val / test / chrono_test).
"""

import json
import math
import os
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont


SEED = 42
DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "screenshots"

CATEGORIES = ["hospital_portal", "diagnostic_lab", "wearable_sync", "insurance_rx"]

# Split brands across train/val/test/chrono so domain_group never leaks
BRANDS_MAIN = {
    "hospital_portal": [
        ("Mayo Clinic", "mayoclinic.org", (12, 75, 142)),
        ("Cleveland Clinic", "clevelandclinic.org", (0, 102, 102)),
        ("Johns Hopkins Medicine", "hopkinsmedicine.org", (0, 45, 114)),
        ("Mass General", "massgeneral.org", (0, 90, 156)),
        ("Mount Sinai", "mountsinai.org", (0, 119, 200)),
        ("Stanford Health", "stanfordhealthcare.org", (140, 21, 21)),
        ("Cedars-Sinai", "cedars-sinai.org", (21, 71, 130)),
        ("NHS Patient Services", "nhs.uk", (0, 94, 184)),
        ("Apollo Hospitals", "apollohospitals.com", (0, 124, 137)),
        ("Kaiser Permanente", "kp.org", (0, 114, 178)),
    ],
    "diagnostic_lab": [
        ("Quest Diagnostics", "questdiagnostics.com", (0, 105, 62)),
        ("LabCorp", "labcorp.com", (0, 75, 135)),
        ("BioReference", "bioreference.com", (26, 82, 118)),
        ("Sonic Healthcare", "sonichealthcare.com", (0, 86, 145)),
        ("Dr Lal PathLabs", "lalpathlabs.com", (255, 120, 0)),
        ("Eurofins Clinical", "eurofins.com", (0, 56, 130)),
    ],
    "wearable_sync": [
        ("Dexcom Clarity", "dexcom.com", (76, 140, 43)),
        ("Medtronic CareLink", "medtronic.com", (0, 75, 135)),
        ("Abbott LibreView", "libreview.com", (0, 156, 222)),
        ("Omron Connect", "omronhealthcare.com", (0, 85, 165)),
        ("Withings Health", "withings.com", (30, 45, 70)),
        ("Fitbit Care", "fitbit.com", (0, 176, 185)),
    ],
    "insurance_rx": [
        ("UnitedHealthcare", "uhc.com", (0, 38, 119)),
        ("BlueCross BlueShield", "bcbs.com", (0, 114, 206)),
        ("Aetna Health", "aetna.com", (125, 63, 152)),
        ("Cigna Healthcare", "cigna.com", (0, 122, 135)),
        ("CVS Caremark", "caremark.com", (204, 0, 0)),
        ("Express Scripts", "express-scripts.com", (0, 91, 153)),
    ],
}

# Unseen brands/campaigns for chronological evaluation (later months)
BRANDS_CHRONO = {
    "hospital_portal": [
        ("NYU Langone Health", "nyulangone.org", (87, 6, 140)),
        ("UCLA Health", "uclahealth.org", (39, 116, 174)),
    ],
    "diagnostic_lab": [
        ("Exact Sciences", "exactsciences.com", (0, 100, 148)),
        ("PathGroup", "pathgroup.com", (40, 90, 120)),
    ],
    "wearable_sync": [
        ("Garmin Health", "garmin.com", (0, 124, 195)),
        ("Oura Care", "ouraring.com", (45, 55, 72)),
    ],
    "insurance_rx": [
        ("Humana Care", "humana.com", (75, 139, 59)),
        ("Walgreens Rx", "walgreens.com", (227, 24, 55)),
    ],
}

BENIGN_PATHS = {
    "hospital_portal": ["/mychart/login", "/patient-portal/results", "/appointments/upcoming", "/messages/inbox"],
    "diagnostic_lab": ["/reports/view", "/lab-results/download", "/patient/portal", "/appointments/check-in"],
    "wearable_sync": ["/device/sync-status", "/account/telemetry", "/sensor/firmware", "/portal/dashboard"],
    "insurance_rx": ["/claims/status", "/prescriptions/refill", "/member/login", "/benefits/summary"],
}

PHISH_TLDS = [".tk", ".xyz", ".top", ".info", ".click", ".online", ".site", ".com", ".org", ".net"]
BENIGN_THIRD_PARTY_DOMAINS = [
    "patient-portal-health.com", "mychart-connect.org", "lab-results-online.info",
    "telemed-care-sync.net", "health-records-portal.com", "clinic-notify.online",
]
SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "rb.gy", "is.gd"]

BENIGN_TEMPLATES = {
    "hospital_portal": [
        "{brand}: Your recent visit summary and lab notes are available in your patient portal.",
        "{brand} Reminder: You have an upcoming appointment scheduled. Sign in to review pre-visit instructions.",
        "{brand}: A new message from your care team is waiting in MyChart. Please review within 24 hours.",
        "{brand}: Action needed — review your updated billing statement in the official patient portal.",
    ],
    "diagnostic_lab": [
        "{brand}: Your diagnostic laboratory report is ready to view in your secure portal.",
        "{brand}: Sample processing complete. Log in to your account to view results.",
        "{brand} Notification: Your fasting blood panel summary has been posted. Sign in to download.",
    ],
    "wearable_sync": [
        "{brand}: Your wearable monitor completed its scheduled data sync. View trends in your dashboard.",
        "{brand} Alert: Sensor calibration reminder due within 24 hours. Open your app or portal to verify.",
        "{brand}: Low battery noticed on your connected health sensor. Check device status.",
    ],
    "insurance_rx": [
        "{brand}: Your prescription refill is ready for pickup or mail-order confirmation.",
        "{brand}: An updated Explanation of Benefits (EOB) document is available in your member account.",
        "{brand}: Coverage renewal information for the upcoming plan year is now posted. Confirm details.",
    ],
}

PHISH_TEMPLATES = {
    "hospital_portal": [
        "URGENT {brand} Notice: Your patient account will be suspended in 24 hours unless you verify your identity immediately.",
        "{brand} Medical Report Ready: Click below to download your confidential lab & imaging report now.",
        "Action Required - {brand}: Unusual sign-in detected on your patient portal. Confirm credentials immediately.",
        "{brand} Billing Alert: Overdue balance detected. Verify insurance and payment details to avoid service interruption.",
    ],
    "diagnostic_lab": [
        "{brand} Urgent Lab Result: Abnormal findings require immediate review. Sign in here to unlock your PDF report.",
        "{brand} Report Notification: Your medical test report is ready. Verify DOB and password to view.",
        "Final Notice from {brand}: Claim your diagnostic report before the secure link expires tonight.",
    ],
    "wearable_sync": [
        "{brand} Critical Sync Error: Your glucose/cardiac monitor is disconnected! Re-authenticate immediately to avoid data loss.",
        "{brand} Account Expiration: Renew your wearable cloud subscription now or monitoring will stop.",
        "Security Alert ({brand}): Device pairing token expired. Log in immediately to re-sync your medical wearable.",
    ],
    "insurance_rx": [
        "{brand} Prescription Hold: Your medication shipment is paused. Confirm member ID and card details now.",
        "{brand} Coverage Suspension Warning: Verify your insurance policy and SSN within 12 hours.",
        "Important {brand} Refund Notice: You are eligible for a medical reimbursement. Sign in to claim.",
    ],
}

# Chronological unseen campaign templates (shifted phrasing, subtler lures)
CHRONO_PHISH_TEMPLATES = {
    "hospital_portal": [
        "{brand} CareConnect: New encrypted clinical document shared by Dr. Patel. Review via secure gateway.",
        "{brand} Portal Update: Two-factor token migration required for continuous patient access.",
    ],
    "diagnostic_lab": [
        "{brand} e-Results: Pathology addendum uploaded. Authenticate with patient credentials to inspect.",
        "{brand} LabLink: Your clinician requested acknowledgment of your latest panel.",
    ],
    "wearable_sync": [
        "{brand} Telemetry Bridge: Firmware v4.2 compliance check pending for your connected monitor.",
        "{brand} Cloud Sync: Remote gateway handshake failed; re-link your device profile.",
    ],
    "insurance_rx": [
        "{brand} Prior-Auth Desk: Pharmacy benefit verification needed before automated dispatch.",
        "{brand} Member Portal: Updated deductible summary requires electronic signature.",
    ],
}


def compute_url_entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def make_benign_url(legit_domain: str, category: str, rng: random.Random) -> Tuple[str, str]:
    """Generate realistic benign healthcare URLs, including third-party portals and SMS shorteners."""
    roll = rng.random()
    path = rng.choice(BENIGN_PATHS[category])
    if roll < 0.72:
        sub = rng.choice(["portal", "my", "secure", "www", "patient"])
        domain = f"{sub}.{legit_domain}"
        q = f"?ref=portal&id={rng.randint(100,999)}" if rng.random() < 0.25 else ""
        return f"https://{domain}{path}{q}", domain
    elif roll < 0.90:
        domain = rng.choice(BENIGN_THIRD_PARTY_DOMAINS)
        slug = legit_domain.split(".")[0]
        return f"https://{domain}/{slug}{path}?v=2", domain
    else:
        short = rng.choice(SHORTENERS)
        token = "".join(rng.choices("abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=7))
        return f"https://{short}/{token}", short


def make_phish_url(brand_name: str, legit_domain: str, category: str, rng: random.Random, chrono: bool = False) -> Tuple[str, str, int]:
    """Generate a realistic phishing URL, its domain, and whether it uses an IP/shortener."""
    slug = legit_domain.split(".")[0]
    tld = rng.choices(PHISH_TLDS, weights=[0.10, 0.12, 0.08, 0.10, 0.07, 0.08, 0.07, 0.20, 0.10, 0.08])[0]
    strategy = rng.choices(
        ["combo_hyphen", "subdomain_spoof", "typosquat", "ip_host", "shortener"],
        weights=[0.35, 0.30, 0.18, 0.07, 0.10] if not chrono else [0.30, 0.35, 0.20, 0.04, 0.11],
    )[0]

    has_ip = 0
    if strategy == "combo_hyphen":
        suffix = rng.choice(["secure-verify", "patient-portal", "auth-login", "report-view", "health-update", "care-sync"])
        domain = f"{slug}-{suffix}{tld}"
        url = f"https://{domain}/login?session={rng.randint(10000,99999)}&verify=1"
    elif strategy == "subdomain_spoof":
        host = rng.choice(["health-records-portal", "secure-med-auth", "cloud-patient-verify", "telemed-gateway"])
        domain = f"{slug}.{host}{tld}"
        url = f"https://{domain}/auth/portal/confirm"
    elif strategy == "typosquat":
        if len(slug) > 4:
            idx = rng.randint(1, len(slug) - 2)
            typo = slug[:idx] + slug[idx + 1] + slug[idx] + slug[idx + 2:]
        else:
            typo = slug + "1"
        domain = f"{typo}-portal{tld}"
        url = f"http://{domain}/signin?ref={slug}"
    elif strategy == "ip_host":
        has_ip = 1
        ip = f"{rng.randint(45, 198)}.{rng.randint(10, 240)}.{rng.randint(1, 254)}.{rng.randint(2, 250)}"
        domain = ip
        url = f"http://{ip}:8080/{slug}/login.php"
    else:
        short = rng.choice(SHORTENERS)
        domain = short
        token = "".join(rng.choices("abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=7))
        url = f"https://{short}/{token}"

    return url, domain, has_ip


def render_screenshot(
    out_path: Path,
    brand_name: str,
    brand_color: Tuple[int, int, int],
    category: str,
    is_phish: int,
    url_str: str,
    rng: random.Random,
    chrono: bool = False,
) -> None:
    """Render a realistic 224x224 webpage screenshot for MobileNetV2."""
    w, h = 224, 224
    # High-fidelity clone flag: ~22% of phishing pages imitate benign styling closely
    clean_clone = bool(is_phish and rng.random() < 0.22)
    # Background: clean off-white for benign, slightly off-tint or noisy for some phishing
    bg_color = (246, 248, 251)
    if is_phish and not clean_clone and rng.random() < 0.45:
        bg_color = (rng.randint(235, 252), rng.randint(235, 248), rng.randint(235, 248))

    img = Image.new("RGB", (w, h), bg_color)
    draw = ImageDraw.Draw(img)

    # 1. Browser address bar at top (y: 0..22)
    draw.rectangle([0, 0, w, 22], fill=(230, 232, 236))
    draw.rounded_rectangle([6, 4, w - 6, 18], radius=4, fill=(255, 255, 255))
    is_https = url_str.startswith("https://")
    pad_color = (34, 139, 34) if is_https else (200, 50, 50)
    draw.rectangle([10, 8, 15, 14], fill=pad_color)
    draw.text((19, 6), url_str[:28], fill=(60, 60, 60))

    # 2. Header banner (y: 22..56)
    header_col = brand_color
    if is_phish and not clean_clone and rng.random() < 0.50:
        header_col = (
            max(0, min(255, brand_color[0] + rng.randint(-45, 45))),
            max(0, min(255, brand_color[1] + rng.randint(-45, 45))),
            max(0, min(255, brand_color[2] + rng.randint(-45, 45))),
        )
    draw.rectangle([0, 22, w, 56], fill=header_col)

    # Logo emblem
    logo_x = 12 if not (is_phish and not clean_clone and rng.random() < 0.35) else rng.randint(8, 30)
    draw.ellipse([logo_x, 28, logo_x + 20, 48], fill=(255, 255, 255))
    draw.line([logo_x + 10, 32, logo_x + 10, 44], fill=header_col, width=2)
    draw.line([logo_x + 4, 38, logo_x + 16, 38], fill=header_col, width=2)
    draw.text((logo_x + 26, 33), brand_name[:18], fill=(255, 255, 255))

    # 3. Urgent warning banner on ~55% of non-clone phishing pages (and ~14% of benign pages)
    card_top = 64
    if (is_phish and not clean_clone and rng.random() < 0.55) or (not is_phish and rng.random() < 0.14):
        banner_col = (210, 45, 45) if is_phish else (230, 140, 30)
        draw.rectangle([14, 60, w - 14, 76], fill=banner_col)
        msg = "URGENT: VERIFY ACCOUNT NOW" if is_phish else "Notice: Verify Contact Info"
        draw.text((20, 63), msg, fill=(255, 255, 255))
        card_top = 82

    # 4. Main login / report card
    card_x1 = 22 if (not is_phish or clean_clone) else rng.randint(14, 28)
    card_x2 = w - card_x1
    card_bottom = 196
    draw.rounded_rectangle([card_x1, card_top, card_x2, card_bottom], radius=6, fill=(255, 255, 255), outline=(210, 215, 220), width=1)

    title_map = {
        "hospital_portal": "Patient Portal Sign In",
        "diagnostic_lab": "Lab Report Access",
        "wearable_sync": "Device Sync Portal",
        "insurance_rx": "Member Verification",
    }
    draw.text((card_x1 + 12, card_top + 8), title_map[category], fill=(30, 35, 45))

    # Input fields
    y_cursor = card_top + 26
    num_fields = 2
    if (is_phish and not clean_clone and rng.random() < 0.55) or (not is_phish and rng.random() < 0.12):
        num_fields = 3

    labels = ["Patient ID / Email", "Password", "DOB / Member ID"]
    for idx in range(num_fields):
        if y_cursor + 24 > card_bottom - 30:
            break
        draw.text((card_x1 + 12, y_cursor), labels[idx], fill=(95, 105, 115))
        draw.rectangle([card_x1 + 12, y_cursor + 11, card_x2 - 12, y_cursor + 24], fill=(248, 250, 252), outline=(180, 190, 200))
        y_cursor += 28

    # Submit button
    btn_y = min(y_cursor + 4, card_bottom - 24)
    btn_col = header_col
    if is_phish and not clean_clone and rng.random() < 0.45:
        btn_col = (215, 55, 40)
    draw.rounded_rectangle([card_x1 + 12, btn_y, card_x2 - 12, btn_y + 18], radius=4, fill=btn_col)
    btn_text = "Continue / Verify" if (is_phish and not clean_clone) else "Sign In"
    draw.text((card_x1 + 48, btn_y + 4), btn_text, fill=(255, 255, 255))

    # 5. Footer
    if not is_phish or rng.random() < 0.35:
        draw.text((20, 206), "HIPAA Secure | Privacy | Terms", fill=(130, 140, 150))

    # Slight visual noise / blur on some phishing clones (and occasional benign compression)
    if is_phish and rng.random() < 0.40:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    elif chrono and rng.random() < 0.30:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.4))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def build_dataset() -> None:
    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    start_date = datetime(2026, 1, 5)

    # Assign main brands to domain-separated splits:
    # 70% train, 15% val, 15% test at the brand/domain_group level where possible
    # We have 28 main brands across 4 categories -> 20 train, 4 val, 4 test (1 per category in val and test!)
    brand_splits: Dict[str, str] = {}
    for cat, blist in BRANDS_MAIN.items():
        shuffled = list(blist)
        rng.shuffle(shuffled)
        brand_splits[shuffled[0][1]] = "val"
        brand_splits[shuffled[1][1]] = "test"
        for _, dom, _ in shuffled[2:]:
            brand_splits[dom] = "train"

    sample_idx = 0

    # Generate Main Dataset (2,400 samples: 1,200 benign + 1,200 phishing)
    # Target counts: ~1,680 train, ~360 val, ~360 test
    split_targets = {"train": 1680, "val": 360, "test": 360}
    brands_by_split_cat: Dict[Tuple[str, str], List[Tuple[str, str, Tuple[int, int, int]]]] = {}
    for cat, blist in BRANDS_MAIN.items():
        for b in blist:
            sp = brand_splits[b[1]]
            brands_by_split_cat.setdefault((sp, cat), []).append(b)

    for sp, n_total in split_targets.items():
        n_half = n_total // 2
        for label in [0, 1]:
            for i in range(n_half):
                cat = CATEGORIES[i % len(CATEGORIES)]
                brand_name, legit_dom, brand_color = rng.choice(brands_by_split_cat[(sp, cat)])
                is_phish = label

                if is_phish == 0:
                    url, domain = make_benign_url(legit_dom, cat, rng)
                    text = rng.choice(BENIGN_TEMPLATES[cat]).format(brand=brand_name)
                    has_ip = 0
                    domain_group = f"benign_{legit_dom}"
                    campaign_id = f"legit_{legit_dom}"
                else:
                    url, domain, has_ip = make_phish_url(brand_name, legit_dom, cat, rng, chrono=False)
                    text = rng.choice(PHISH_TEMPLATES[cat]).format(brand=brand_name)
                    domain_group = f"phish_{legit_dom}_{sp}"
                    campaign_id = f"camp_{cat}_{sp}_{i % 6}"

                # Metadata generation (realistic overlapping distributions)
                has_https = 1 if url.startswith("https://") else 0
                if is_phish == 0:
                    domain_age = int(np.clip(np_rng.normal(2400, 900), 180, 7000))
                    cert_age = int(np.clip(np_rng.normal(220, 110), 15, 730))
                    cert_dv_free = int(rng.random() < 0.25)
                    redirect_count = int(rng.choices([0, 1, 2], weights=[0.70, 0.25, 0.05])[0])
                    dns_ttl = int(rng.choice([3600, 14400, 43200, 86400]))
                    has_spf_dmarc = int(rng.random() < 0.92)
                    reputation = float(np.clip(np_rng.normal(0.86, 0.09), 0.35, 1.0))
                    brand_sim = float(np.clip(np_rng.normal(0.88, 0.08), 0.55, 1.0))
                else:
                    # 10% compromised older domains for realism
                    if rng.random() < 0.10:
                        domain_age = int(np.clip(np_rng.normal(1100, 400), 180, 3000))
                    else:
                        domain_age = int(np.clip(np_rng.exponential(28), 1, 180))
                    cert_age = int(np.clip(np_rng.exponential(22), 1, 180)) if has_https else 0
                    cert_dv_free = int(rng.random() < 0.85) if has_https else 0
                    redirect_count = int(rng.choices([0, 1, 2, 3, 4], weights=[0.20, 0.30, 0.25, 0.15, 0.10])[0])
                    dns_ttl = int(rng.choice([60, 120, 300, 600, 3600]))
                    has_spf_dmarc = int(rng.random() < 0.28)
                    reputation = float(np.clip(np_rng.normal(0.26, 0.14), 0.0, 0.75))
                    brand_sim = float(np.clip(np_rng.normal(0.42, 0.18), 0.05, 0.85))

                # Explicit missing metadata (~8% of samples)
                metadata_missing = int(rng.random() < 0.08)
                if metadata_missing:
                    domain_age = -1
                    cert_age = -1
                    dns_ttl = -1
                    reputation = -1.0

                subdomain_depth = max(0, domain.count(".") - 1) if not has_ip else 0
                special_chars = sum(url.count(c) for c in ["-", "_", "?", "=", "&", "@", "%", "~"])

                ts = start_date + timedelta(days=rng.randint(0, 260), hours=rng.randint(0, 23))
                sample_id = f"MPG_{sample_idx:05d}"
                img_rel = f"screenshots/{sample_id}.png"
                render_screenshot(DATA_DIR / img_rel, brand_name, brand_color, cat, is_phish, url, rng, chrono=False)

                records.append({
                    "sample_id": sample_id,
                    "split": sp,
                    "label": is_phish,
                    "category": cat,
                    "brand": brand_name,
                    "domain_group": domain_group,
                    "campaign_id": campaign_id,
                    "timestamp": ts.isoformat(),
                    "url": url,
                    "notification_text": text,
                    "screenshot_path": img_rel,
                    "domain_age_days": domain_age,
                    "has_https": has_https,
                    "cert_age_days": cert_age,
                    "cert_is_dv_free": cert_dv_free,
                    "redirect_count": redirect_count,
                    "dns_ttl": dns_ttl,
                    "has_spf_dmarc": has_spf_dmarc,
                    "reputation_score": round(reputation, 4),
                    "domain_brand_similarity": round(brand_sim, 4),
                    "url_length": len(url),
                    "subdomain_depth": subdomain_depth,
                    "special_char_count": special_chars,
                    "has_ip_in_url": has_ip,
                    "metadata_missing_flag": metadata_missing,
                    "provenance": "synthetic_healthcare_multimodal_v1",
                })
                sample_idx += 1

    # Generate Chronological Unseen Campaigns (400 samples: 200 benign, 200 phishing)
    chrono_start = datetime(2026, 10, 1)
    for label in [0, 1]:
        for i in range(200):
            cat = CATEGORIES[i % len(CATEGORIES)]
            brand_name, legit_dom, brand_color = rng.choice(BRANDS_CHRONO[cat])
            is_phish = label

            if is_phish == 0:
                url, domain = make_benign_url(legit_dom, cat, rng)
                text = rng.choice(BENIGN_TEMPLATES[cat]).format(brand=brand_name)
                has_ip = 0
                domain_group = f"chrono_benign_{legit_dom}"
                campaign_id = f"chrono_legit_{legit_dom}"
            else:
                url, domain, has_ip = make_phish_url(brand_name, legit_dom, cat, rng, chrono=True)
                text = rng.choice(CHRONO_PHISH_TEMPLATES[cat]).format(brand=brand_name)
                domain_group = f"chrono_phish_{legit_dom}"
                campaign_id = f"chrono_camp_{cat}_{i % 4}"

            has_https = 1 if url.startswith("https://") else 0
            if is_phish == 0:
                domain_age = int(np.clip(np_rng.normal(2200, 800), 180, 6500))
                cert_age = int(np.clip(np_rng.normal(200, 100), 10, 700))
                cert_dv_free = int(rng.random() < 0.28)
                redirect_count = int(rng.choices([0, 1, 2], weights=[0.65, 0.28, 0.07])[0])
                dns_ttl = int(rng.choice([3600, 14400, 43200, 86400]))
                has_spf_dmarc = int(rng.random() < 0.90)
                reputation = float(np.clip(np_rng.normal(0.84, 0.10), 0.30, 1.0))
                brand_sim = float(np.clip(np_rng.normal(0.87, 0.09), 0.50, 1.0))
            else:
                # Newer zero-day phishing: higher HTTPS adoption, slightly more realistic metadata
                domain_age = int(np.clip(np_rng.exponential(35), 1, 210))
                cert_age = int(np.clip(np_rng.exponential(28), 1, 180)) if has_https else 0
                cert_dv_free = int(rng.random() < 0.80) if has_https else 0
                redirect_count = int(rng.choices([0, 1, 2, 3], weights=[0.25, 0.35, 0.25, 0.15])[0])
                dns_ttl = int(rng.choice([120, 300, 600, 1800, 3600]))
                has_spf_dmarc = int(rng.random() < 0.38)
                reputation = float(np.clip(np_rng.normal(0.34, 0.15), 0.0, 0.80))
                brand_sim = float(np.clip(np_rng.normal(0.48, 0.18), 0.10, 0.88))

            metadata_missing = int(rng.random() < 0.10)
            if metadata_missing:
                domain_age = -1
                cert_age = -1
                dns_ttl = -1
                reputation = -1.0

            subdomain_depth = max(0, domain.count(".") - 1) if not has_ip else 0
            special_chars = sum(url.count(c) for c in ["-", "_", "?", "=", "&", "@", "%", "~"])

            ts = chrono_start + timedelta(days=rng.randint(0, 75), hours=rng.randint(0, 23))
            sample_id = f"MPG_{sample_idx:05d}"
            img_rel = f"screenshots/{sample_id}.png"
            render_screenshot(DATA_DIR / img_rel, brand_name, brand_color, cat, is_phish, url, rng, chrono=True)

            records.append({
                "sample_id": sample_id,
                "split": "chrono_test",
                "label": is_phish,
                "category": cat,
                "brand": brand_name,
                "domain_group": domain_group,
                "campaign_id": campaign_id,
                "timestamp": ts.isoformat(),
                "url": url,
                "notification_text": text,
                "screenshot_path": img_rel,
                "domain_age_days": domain_age,
                "has_https": has_https,
                "cert_age_days": cert_age,
                "cert_is_dv_free": cert_dv_free,
                "redirect_count": redirect_count,
                "dns_ttl": dns_ttl,
                "has_spf_dmarc": has_spf_dmarc,
                "reputation_score": round(reputation, 4),
                "domain_brand_similarity": round(brand_sim, 4),
                "url_length": len(url),
                "subdomain_depth": subdomain_depth,
                "special_char_count": special_chars,
                "has_ip_in_url": has_ip,
                "metadata_missing_flag": metadata_missing,
                "provenance": "synthetic_healthcare_chrono_v1",
            })
            sample_idx += 1

    df = pd.DataFrame(records)
    df.to_csv(DATA_DIR / "dataset.csv", index=False)

    summary = {
        "total_samples": int(len(df)),
        "splits": df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "categories": df["category"].value_counts().to_dict(),
        "seed": SEED,
        "provenance_note": "Programmatically synthesized multimodal healthcare dataset (URL+text, 224x224 rendered PNG screenshots, domain-security metadata) with domain-group separation and chronological unseen-campaign holdout.",
    }
    with open(DATA_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Dataset built successfully:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build_dataset()
