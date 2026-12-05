"""
grid_parser.py – transforme l'image PNG d'une semaine PRONOTE Campus en liste de cours.

Sur https://edt.groupemontroland.fr/<année>/diplomes.htm la grille de l'emploi du temps n'est
PAS du HTML : c'est une balise <img> (ex. « D0000000063S0000000004000_4-Po.png »).
Il n'y a donc aucun texte à lire dans le DOM ; on analyse l'image :

  1. OCR global (Tesseract) -> noms des jours (en-tête) et heures (colonne de gauche)
     = calibration des axes : position en pixels -> jour / heure ;
  2. détection des blocs colorés (OpenCV) = un bloc par cours ;
  3. OCR de chaque bloc -> matière, professeur, salle (heuristiques : voir _classify).

Tout ce qui est « réglable » est regroupé en haut du fichier.
"""
from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract

log = logging.getLogger("grid_parser")

# ----------------------------------------------------------------------------- réglages
OCR_SCALE = 2             # agrandissement avant l'OCR global
BLOCK_OCR_SCALE = 3       # agrandissement avant l'OCR d'un bloc
SAT_MIN = 10              # saturation mini (0-255) d'un pixel « coloré » = fond d'un cours
MIN_BLOCK_W = 30          # taille mini d'un bloc de cours (pixels)
MIN_BLOCK_H = 18
SNAP_MINUTES = 5          # arrondi des heures déduites de la géométrie
HOUR_LABEL_OFFSET_MIN = 0 # à ajuster si toutes les heures sont décalées (ex. 30 si les
                          # libellés d'heure sont écrits au milieu de la ligne et non sur le trait)
MIN_HOUR, MAX_HOUR = 6, 22

DAY_NAMES = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

HOUR_RE = re.compile(r"^(\d{1,2})[hH:](\d{2})?$")
TIME_RANGE_RE = re.compile(
    r"(\d{1,2})\s*[hH:]\s*(\d{2})?\s*(?:[-–—>]|à)\s*(\d{1,2})\s*[hH:]\s*(\d{2})?"
)
# Heuristiques de classement des lignes d'un bloc (à ajuster d'après les logs « bloc … »)
ROOM_RE = re.compile(
    r"^(?:salle\b.*|sal\.\s*\S+|amphi\b.*|labo\b.*|visio\b.*|distanciel\b.*"
    r"|[A-Za-z]{1,3}[ .\-]?\d{1,3}[A-Za-z]?)$",
    re.I,
)
TITLES = {"m", "mme", "mlle", "mr", "dr", "pr"}


@dataclass
class Course:
    day: date
    start: time
    end: time
    subject: str
    teacher: str = ""
    room: str = ""
    raw: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- OCR utilitaires
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


@lru_cache(maxsize=1)
def _ocr_lang() -> str:
    try:
        langs = set(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001
        langs = {"eng"}
    if "fra" in langs:
        return "fra"
    log.warning("Langue Tesseract « fra » absente : OCR en anglais (accents mal lus).")
    return "eng"


def _ocr_words(gray: np.ndarray) -> list[dict]:
    big = cv2.resize(gray, None, fx=OCR_SCALE, fy=OCR_SCALE, interpolation=cv2.INTER_CUBIC)
    data = pytesseract.image_to_data(
        big, lang=_ocr_lang(), config="--psm 11", output_type=pytesseract.Output.DICT
    )
    words = []
    for i, txt in enumerate(data["text"]):
        txt = (txt or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1
        if not txt or conf < 0:
            continue
        x, y = data["left"][i] / OCR_SCALE, data["top"][i] / OCR_SCALE
        w, h = data["width"][i] / OCR_SCALE, data["height"][i] / OCR_SCALE
        words.append({"text": txt, "conf": conf, "x": x, "y": y, "w": w, "h": h,
                      "cx": x + w / 2, "cy": y + h / 2})
    return words


# ----------------------------------------------------------------------------- calibration
def _hour_axis(words: list[dict], x_limit: float):
    """Régression y = p * heures + q à partir des libellés d'heure (« 8h », « 08:00 »...)."""
    pts = []
    for w in words:
        if w["cx"] > x_limit:
            continue
        m = HOUR_RE.match(w["text"].replace(" ", ""))
        if not m:
            continue
        hours = int(m.group(1)) + (int(m.group(2)) / 60 if m.group(2) else 0)
        if MIN_HOUR <= hours <= MAX_HOUR:
            pts.append((w["cy"], hours, w))
    if len({round(h, 2) for _, h, _ in pts}) < 2:
        return None
    ys = np.array([p[0] for p in pts])
    hs = np.array([p[1] for p in pts])
    p, q = np.polyfit(hs, ys, 1)
    if len(pts) >= 3:  # retire les valeurs aberrantes puis recalcule
        keep = np.abs(ys - (p * hs + q)) < 0.25 * abs(p)
        if keep.sum() >= 2 and len(set(hs[keep])) >= 2:
            p, q = np.polyfit(hs[keep], ys[keep], 1)
            pts = [pt for pt, k in zip(pts, keep) if k]
    if p <= 0:
        return None
    return float(p), float(q), pts


def _day_axis(words: list[dict], img_w: int, img_h: int, label_right: float):
    """Centre de la colonne du jour i : a * i + b."""
    found: dict[int, list[dict]] = {}
    for w in words:
        if w["cy"] > img_h * 0.30:
            continue
        n = _norm(w["text"])
        if len(n) < 4:
            continue
        best, ratio = None, 0.0
        for i, name in enumerate(DAY_NAMES):
            r = difflib.SequenceMatcher(None, n[: len(name)], name).ratio()
            if r > ratio:
                best, ratio = i, r
        if best is not None and ratio >= 0.75:
            found.setdefault(best, []).append(w)

    header_bottom = max((w["y"] + w["h"] for ws in found.values() for w in ws), default=0.0)
    if len(found) >= 2:
        idx = np.array(sorted(found))
        cx = np.array([np.mean([w["cx"] for w in found[i]]) for i in idx])
        a, b = np.polyfit(idx, cx, 1)
        if a > 20:
            return float(a), float(b), sorted(found), header_bottom
    # repli : 6 colonnes égales entre la colonne des heures et le bord droit
    log.warning("Noms de jours non reconnus (%d trouvés) : repli sur 6 colonnes égales.", len(found))
    left = label_right if label_right > 0 else img_w * 0.08
    a = (img_w - left) / 6
    return float(a), float(left + a / 2), [], header_bottom


# ----------------------------------------------------------------------------- blocs de cours
def _find_blocks(img: np.ndarray, grid_left: float, grid_top: float) -> list[tuple[int, int, int, int]]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 1] >= SAT_MIN).astype(np.uint8) * 255
    mask[: int(grid_top), :] = 0
    mask[:, : int(grid_left)] = 0
    # 1) bouche les « trous » laissés par le texte, 2) supprime les traits fins (quadrillage)
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    img_area = img.shape[0] * img.shape[1]
    blocks = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w < MIN_BLOCK_W or h < MIN_BLOCK_H:
            continue
        if area < 0.5 * w * h or area > 0.6 * img_area:
            continue
        blocks.append((x, y, w, h))
    return blocks


def _ocr_block(img: np.ndarray, rect: tuple[int, int, int, int]) -> list[str]:
    x, y, w, h = rect
    pad = 2
    crop = img[y + pad : y + h - pad, x + pad : x + w - pad]
    if crop.size == 0:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=BLOCK_OCR_SCALE, fy=BLOCK_OCR_SCALE, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:  # fond sombre / texte clair -> on inverse
        th = 255 - th
    th = cv2.copyMakeBorder(th, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    txt = pytesseract.image_to_string(th, lang=_ocr_lang(), config="--psm 6")
    lines = []
    for ln in txt.splitlines():
        ln = ln.strip(" |_—\t")
        if len(ln) >= 2 and re.search(r"[A-Za-zÀ-ÿ0-9]", ln):
            lines.append(ln)
    return lines


def _looks_like_name(line: str) -> bool:
    if re.search(r"\d", line) or len(line) > 40:
        return False
    tokens = re.findall(r"[A-Za-zÀ-ÿ'’\-]+\.?", line)
    if not 1 <= len(tokens) <= 4:
        return False
    has_upper = any(t.rstrip(".").isupper() and len(t.rstrip(".")) >= 2 for t in tokens)
    has_title = any(t.rstrip(".").lower() in TITLES for t in tokens)
    return has_upper or has_title


def _classify(lines: list[str]) -> tuple[str, str, str]:
    """Hypothèse : 1re ligne = matière ; puis professeur ; salle en dernier."""
    lines = list(lines)
    room = teacher = ""
    for i in range(len(lines) - 1, 0, -1):
        if ROOM_RE.match(lines[i]):
            room = lines.pop(i)
            break
    for i in range(len(lines) - 1, 0, -1):
        if _looks_like_name(lines[i]):
            teacher = lines.pop(i)
            break
    return " ".join(lines).strip(), teacher, room


def _minutes_to_time(m: int) -> time | None:
    if not (MIN_HOUR * 60 <= m <= (MAX_HOUR + 1) * 60):
        return None
    return time(min(m, 1439) // 60, min(m, 1439) % 60)


def _snap(minutes: float) -> int:
    return int(round(minutes / SNAP_MINUTES) * SNAP_MINUTES)


# ----------------------------------------------------------------------------- point d'entrée
def parse_week(png: bytes, monday: date, debug_path: str | Path | None = None) -> list[Course]:
    """Analyse l'image d'une semaine ; `monday` = date du lundi de cette semaine."""
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image illisible (ce n'est pas un PNG valide).")
    H, W = img.shape[:2]
    log.info("Image %dx%d px", W, H)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    words = _ocr_words(gray)
    log.debug("Mots OCR : %s", [w["text"] for w in words][:80])

    # axe des heures (colonne de gauche, ~20 % de la largeur) puis axe des jours
    hour = _hour_axis(words, x_limit=W * 0.20)
    label_right = max((w["x"] + w["w"] for _, _, w in hour[2]), default=0.0) if hour else 0.0
    a, b, days_found, header_bottom = _day_axis(words, W, H, label_right)
    log.info("Jours reconnus : %s | largeur de colonne ≈ %.0f px",
             [DAY_NAMES[i] for i in days_found] or "aucun", a)

    courses: list[Course] = []
    if hour is None:
        log.error("Libellés d'heure non reconnus : calibration verticale impossible. "
                  "Mots lus (20 premiers) : %s", [w["text"] for w in words][:20])
    p, q = (hour[0], hour[1]) if hour else (None, None)

    grid_left = max(0.0, b - a / 2 - 2)  # bord gauche de la colonne du lundi
    blocks = _find_blocks(img, grid_left=grid_left, grid_top=header_bottom + 2)
    log.info("%d bloc(s) coloré(s) détecté(s)", len(blocks))

    n_cols = len(DAY_NAMES)
    centers = [a * i + b for i in range(n_cols)]
    annotated = img.copy() if debug_path else None

    for (x, y, w, h) in sorted(blocks, key=lambda r: (r[0], r[1])):
        lines = _ocr_block(img, (x, y, w, h))
        log.info("bloc x=%d y=%d w=%d h=%d -> %s", x, y, w, h, lines)
        if not lines:
            continue

        # jours couverts par le bloc (1 en général ; plusieurs si le bloc est très large)
        covered = [i for i, c in enumerate(centers[:6]) if x <= c <= x + w]
        if not covered:
            covered = [int(np.argmin([abs((x + w / 2) - c) for c in centers[:6]]))]

        # heures : d'abord dans le texte du bloc (« 08:00 - 12:00 »), sinon géométrie
        start = end = None
        text_lines = []
        for ln in lines:
            m = TIME_RANGE_RE.search(ln)
            if m and start is None:
                s = _minutes_to_time(int(m.group(1)) * 60 + int(m.group(2) or 0))
                e = _minutes_to_time(int(m.group(3)) * 60 + int(m.group(4) or 0))
                if s and e and s < e:
                    start, end = s, e
                    continue
            text_lines.append(ln)
        if start is None and p is not None:
            s_min = _snap(((y - q) / p) * 60 - HOUR_LABEL_OFFSET_MIN)
            e_min = _snap(((y + h - q) / p) * 60 - HOUR_LABEL_OFFSET_MIN)
            start, end = _minutes_to_time(s_min), _minutes_to_time(e_min)
        if not (start and end and start < end):
            log.warning("bloc ignoré (heures introuvables ou incohérentes) : %s", lines)
            continue

        subject, teacher, room = _classify(text_lines)
        if not subject:
            subject = text_lines[0] if text_lines else lines[0]
        for i in covered:
            courses.append(Course(monday + timedelta(days=i), start, end, subject, teacher, room, lines))

        if annotated is not None:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
            label = f"{start:%H:%M}-{end:%H:%M}"
            cv2.putText(annotated, label, (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    if annotated is not None:
        for i in range(6):
            cv2.line(annotated, (int(centers[i]), 0), (int(centers[i]), H), (255, 0, 0), 1)
        if p is not None:
            for hh in range(MIN_HOUR, MAX_HOUR + 1):
                yy = int(p * hh + q)
                if 0 <= yy < H:
                    cv2.line(annotated, (0, yy), (int(max(label_right, 40)), yy), (0, 160, 0), 1)
                    cv2.putText(annotated, f"{hh}h", (2, yy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 160, 0), 1)
        Path(debug_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), annotated)

    # dédoublonnage + tri stable
    uniq = {(c.day, c.start, c.end, c.subject, c.teacher, c.room): c for c in courses}
    return sorted(uniq.values(), key=lambda c: (c.day, c.start, c.subject, c.room))
