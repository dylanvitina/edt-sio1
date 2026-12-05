"""
grid_parser.py – lit l'image PNG d'une semaine PRONOTE Campus (Pôle Alternance Formation).

La grille publiée sur https://edt.groupemontroland.fr/<année>/diplomes.htm est une IMAGE :
  * en-tête : « lundi 07/12 », « mardi 08/12 »… (une colonne par jour, du lundi au vendredi) ;
  * lignes  : 11 créneaux de hauteur égale, de 8h00 à 19h05 (la hauteur n'est PAS proportionnelle
              à l'heure : les pauses sont absorbées dans les créneaux) ;
  * cours   : rectangles colorés contenant « titre / professeur / [groupe] / salle » ;
              l'heure de début est écrite dans une petite étiquette en haut à gauche du bloc,
              l'heure de fin en bas à gauche (absente si un autre cours suit immédiatement).

Méthode : quadrillage (lignes noires) -> colonnes/créneaux ; blocs colorés -> cours ;
étiquettes d'heure (OCR) avec le tableau des créneaux en secours ; OCR du texte de chaque bloc.
Tout ce qui est réglable est regroupé juste en dessous.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract

log = logging.getLogger("grid_parser")

# ----------------------------------------------------------------------------- réglages
# Créneaux officiels de l'établissement, du haut vers le bas de la grille (11 lignes de même
# hauteur). Les pauses (9h50-10h10 et 15h05-15h25) ne sont pas des lignes : elles sont absorbées
# par le créneau voisin ; le repas (12h00-13h15) est la ligne vide du milieu.
# Un cours peut couvrir plusieurs créneaux (ex. 08:00 -> 12:00) : son début et sa fin sont
# toujours alignés sur ces bornes officielles.
# ATTENTION : les 2 dernières lignes (17h15 -> 18h10 -> 19h05) sont déduites de la grille
# (l'axe affiche 19h05) ; elles ne figurent pas dans la liste officielle fournie.
SLOTS = [
    ("08:00", "08:55"), ("08:55", "09:50"), ("10:10", "11:05"), ("11:05", "12:00"),
    ("12:00", "13:15"),                                   # repas
    ("13:15", "14:10"), ("14:10", "15:05"), ("15:25", "16:20"), ("16:20", "17:15"),
    ("17:15", "18:10"), ("18:10", "19:05"),
]
SNAP_TOLERANCE_MIN = 5    # une étiquette lue à moins de 5 min d'une borne officielle est « aimantée »
                          # dessus (corrige une faute de lecture type 8h56) ; au-delà, elle est
                          # conservée telle quelle (horaire exceptionnel réel)
SAT_MIN = 10              # saturation mini (0-255) d'un pixel « coloré » = fond d'un cours
MIN_BLOCK_W, MIN_BLOCK_H = 40, 30
LABEL_W, LABEL_H = 38, 17 # taille de la zone des étiquettes d'heure (coin gauche des blocs)
LABEL_TOLERANCE_MIN = 30  # une étiquette lue à plus de 30 min du créneau attendu est ignorée
TEXT_SCALE = 4            # agrandissement avant l'OCR du texte d'un bloc
LABEL_SCALE = 6           # agrandissement avant l'OCR d'une étiquette d'heure
# Corrections des confusions classiques de l'OCR (regex, remplacement). À compléter au besoin
# en regardant les lignes « OCR : [...] » du journal.
OCR_FIXES = [
    (r"\bCE\s+JM\b", "CEJM"),
    (r"S[1Il8]0[1Il]|S[1Il8][O0]1|SIO[Il]", "SIO1"),
    (r"\bGENTE\s+LET\b", "GENTELET"),
    (r"\bCAMI?N\b", "CAVIN"),
]

ROOM_RE = re.compile(r"^(?:salle\b.*|[A-Za-z]{1,2}\s?\d{1,3}[A-Za-z]?\b.*)$", re.I)
ROOM_CODE_RE = re.compile(r"^([A-Za-z]{0,2}\s?\d{1,3}[A-Za-z]?)\b")
TEACHER_RE = re.compile(r"^[A-ZÀ-ÖØ-Þ][A-ZÀ-ÖØ-Þ'’\- ]{1,}$")   # NOM en majuscules


class ParseError(RuntimeError):
    """L'image n'a pas pu être interprétée (la semaine est ignorée, l'ancien contenu est gardé)."""


@dataclass
class Course:
    day: date
    start: time
    end: time
    subject: str
    teacher: str = ""
    room: str = ""          # code court (« A13 ») -> LOCATION
    room_detail: str = ""   # texte complet de la salle (« A13 - 34 places (+ 2 tables doubles) »)
    extra: str = ""         # groupes / promotions (« FED1 », « <SIO1>SLAM »)
    raw: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- OCR
@lru_cache(maxsize=1)
def _lang() -> str:
    try:
        langs = set(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001
        langs = {"eng"}
    if "fra" in langs:
        return "fra"
    log.warning("Langue Tesseract « fra » absente : OCR en anglais (accents mal lus).")
    return "eng"


def _ocr(gray: np.ndarray, scale: int, config: str, lang: str | None = None) -> str:
    big = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:  # texte clair sur fond sombre -> on inverse
        th = 255 - th
    th = cv2.copyMakeBorder(th, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    return pytesseract.image_to_string(th, lang=lang or _lang(), config=config)


# ----------------------------------------------------------------------------- géométrie
def _groups(values: np.ndarray) -> list[int]:
    """Regroupe des indices consécutifs et renvoie le centre de chaque groupe."""
    out: list[list[int]] = []
    for v in values:
        if out and v - out[-1][-1] <= 1:
            out[-1].append(int(v))
        else:
            out.append([int(v)])
    return [int(round((g[0] + g[-1]) / 2)) for g in out]


def _grid_geometry(gray: np.ndarray):
    """Renvoie (header_top, grid_top, grid_bottom, bornes x des colonnes).

    Les traits du quadrillage sont interrompus par les blocs et les étiquettes : on compte donc les
    pixels sombres par ligne / par colonne au lieu de chercher des traits continus."""
    H, W = gray.shape
    dark = gray < 90
    rows = np.where(dark.sum(axis=1) >= 0.5 * W)[0]
    ys = _groups(rows)
    if len(ys) < 3:
        raise ParseError(f"Quadrillage introuvable (lignes y={ys}).")
    header_top, grid_top, grid_bottom = ys[0], ys[1], ys[-1]
    band = dark[header_top : grid_bottom + 1]
    xs = _groups(np.where(band.sum(axis=0) >= 0.6 * band.shape[0])[0])

    # colonnes : lignes verticales régulièrement espacées (l'axe des heures, à gauche, est écarté)
    gaps = np.diff(xs)
    wide = gaps[gaps > 100]
    if len(wide) == 0:
        raise ParseError(f"Colonnes introuvables (x={xs}).")
    colw = float(np.median(wide))
    bounds = [xs[-1]]
    for x in reversed(xs[:-1]):
        if abs((bounds[0] - x) - colw) <= 0.15 * colw:
            bounds.insert(0, x)
    # au cas où la bordure gauche de la 1re colonne n'aurait pas été détectée
    left = int(round(bounds[0] - colw))
    if left > 60 and all(abs(left - x) > 8 for x in xs):
        bounds.insert(0, left)
    if len(bounds) < 2:
        raise ParseError(f"Colonnes introuvables (x={xs}).")
    return header_top, grid_top, grid_bottom, bounds


def _read_dates(gray, header_top, grid_top, bounds, monday: date) -> list[date]:
    """Date de chaque colonne : lue dans l'en-tête (« lundi 07/12 »), sinon lundi + rang."""
    dates = []
    for i in range(len(bounds) - 1):
        guess = monday + timedelta(days=i)
        cell = gray[header_top + 2 : grid_top - 1, bounds[i] + 2 : bounds[i + 1] - 1]
        found = None
        if cell.size:
            txt = _ocr(cell, 4, "--psm 7")
            m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", txt)
            if m:
                cands = []
                for y in (monday.year - 1, monday.year, monday.year + 1):
                    try:
                        cands.append(date(y, int(m.group(2)), int(m.group(1))))
                    except ValueError:
                        pass
                if cands:
                    found = min(cands, key=lambda d: abs((d - guess).days))
        if found is None or abs((found - guess).days) > 3:
            if found is not None:
                log.warning("Date d'en-tête incohérente (%s) : on utilise %s", found, guess)
            found = guess
        dates.append(found)
    return dates


# ----------------------------------------------------------------------------- blocs et heures
def _find_blocks(img, grid_top, grid_bottom, x_left, x_right):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b, g, r = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    magenta = (r > 200) & (b > 200) & (g < 120)               # trait rose horizontal de la grille
    mask = ((hsv[..., 1] >= SAT_MIN) & ~magenta).astype(np.uint8) * 255
    out = np.zeros_like(mask)
    out[grid_top + 1 : grid_bottom, x_left + 1 : x_right] = mask[grid_top + 1 : grid_bottom, x_left + 1 : x_right]
    colored_ratio = float((out > 0).mean())
    # les contours noirs d'1 px séparent les blocs voisins : pas de fermeture morphologique
    n, _, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=4)
    blocks = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w < MIN_BLOCK_W or h < MIN_BLOCK_H or area < 0.5 * w * h:
            continue
        blocks.append((x, y, w, h))
    return blocks, colored_ratio


def _hhmm(s: str) -> int:
    return int(s[:2]) * 60 + int(s[3:5])


def _to_time(minutes: int) -> time:
    return time(minutes // 60, minutes % 60)


def _has_label(gray: np.ndarray, x: int, y: int) -> bool:
    """Une étiquette d'heure est un petit cadre BLANC posé sur le fond coloré du bloc."""
    zone = gray[max(y, 0) : y + LABEL_H, max(x, 0) : x + LABEL_W]
    return zone.size > 0 and float((zone >= 245).mean()) > 0.25


def _read_label(gray: np.ndarray, x: int, y: int) -> int | None:
    """Lit une étiquette d'heure (« 8h55 ») dans la zone (x, y, LABEL_W, LABEL_H) ; minutes ou None."""
    if not _has_label(gray, x, y):
        return None
    zone = gray[max(y, 0) : y + LABEL_H, max(x, 0) : x + LABEL_W]
    txt = _ocr(zone, LABEL_SCALE, "--psm 7 -c tessedit_char_whitelist=0123456789hH:", lang="eng")
    m = re.search(r"(\d{1,2})\s*[hH:]\s*(\d{2})", txt)
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    return h * 60 + mi if h < 24 and mi < 60 else None


def _snap(value: int, candidates: list[int]) -> int:
    """Aimante `value` sur la borne officielle la plus proche (si elle est à moins de SNAP_TOLERANCE_MIN)."""
    nearest = min(candidates, key=lambda c: abs(c - value))
    return nearest if abs(nearest - value) <= SNAP_TOLERANCE_MIN else value


def _block_times(gray, rect, grid_top, row_h, n_rows):
    """Début et fin d'un bloc, en minutes.

    1. La position du bloc donne les créneaux couverts -> bornes officielles (SLOTS).
    2. Si l'étiquette d'heure du coin (haut = début, bas = fin) est lisible et plausible, elle
       remplace la borne du créneau ; elle est aimantée sur la borne officielle la plus proche."""
    x, y, w, h = rect
    r_top = int(round((y - 1 - grid_top) / row_h))
    r_bot = int(round((y + h + 1 - grid_top) / row_h))
    r_top = min(max(r_top, 0), n_rows - 1)
    r_bot = min(max(r_bot, r_top + 1), n_rows)
    model_start = _hhmm(SLOTS[r_top][0])
    model_end = _hhmm(SLOTS[r_bot - 1][1])
    official_starts = sorted({_hhmm(a) for a, _ in SLOTS})
    official_ends = sorted({_hhmm(b) for _, b in SLOTS})

    start, end = model_start, model_end
    lab_s = _read_label(gray, x - 1, y - 1)
    if lab_s is not None and abs(lab_s - model_start) <= LABEL_TOLERANCE_MIN:
        start = _snap(lab_s, official_starts)
        if start != model_start:
            log.info("début : étiquette %s ≠ créneau %s -> %s retenu",
                     _to_time(lab_s), _to_time(model_start), _to_time(start))
    lab_e = _read_label(gray, x - 1, y + h - LABEL_H + 1)
    if lab_e is not None and abs(lab_e - model_end) <= LABEL_TOLERANCE_MIN:
        end = _snap(lab_e, official_ends)
        if end != model_end:
            log.info("fin : étiquette %s ≠ créneau %s -> %s retenu",
                     _to_time(lab_e), _to_time(model_end), _to_time(end))
    return start, end


# ----------------------------------------------------------------------------- texte d'un bloc
def _block_lines(img: np.ndarray, rect, gray_full: np.ndarray | None = None) -> list[str]:
    x, y, w, h = rect
    crop = img[y : y + h, x : x + w].copy()
    g_full = gray_full if gray_full is not None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fill = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
    # on efface les étiquettes d'heure, mais seulement là où il y en a vraiment un
    if _has_label(g_full, x - 1, y - 1):
        crop[0:LABEL_H, 0:LABEL_W] = fill
    if _has_label(g_full, x - 1, y + h - LABEL_H + 1):
        crop[h - LABEL_H : h, 0:LABEL_W] = fill
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    fill_gray = float(np.median(gray))
    if fill_gray < 110:                       # fond sombre / texte clair -> on inverse
        gray, fill_gray = 255 - gray, 255 - fill_gray
    big = cv2.resize(gray, None, fx=TEXT_SCALE, fy=TEXT_SCALE, interpolation=cv2.INTER_LANCZOS4)
    big = cv2.addWeighted(big, 1.8, cv2.GaussianBlur(big, (0, 0), 2), -0.8, 0)   # netteté
    _, th = cv2.threshold(big, 0.7 * fill_gray, 255, cv2.THRESH_BINARY)          # texte sombre
    th = cv2.copyMakeBorder(th, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    txt = pytesseract.image_to_string(th, lang=_lang(), config="--psm 6")
    lines = []
    for ln in txt.splitlines():
        ln = ln.strip(" |_—\t")
        for pattern, repl in OCR_FIXES:
            ln = re.sub(pattern, repl, ln)
        if len(ln) >= 2 and re.search(r"[A-Za-zÀ-ÿ0-9]", ln):
            lines.append(ln)
    return lines


def _classify(lines: list[str]) -> tuple[str, str, str, str, str]:
    """(titre, professeur(s), salle courte, salle détaillée, groupes) d'après l'ordre des lignes :
    titre (gras) / professeur(s) EN MAJUSCULES / groupes éventuels / salle (italique, en dernier)."""
    lines = list(lines)
    title = [lines.pop(0)] if lines else []
    room_detail = ""
    if lines and ROOM_RE.match(lines[-1]) and not TEACHER_RE.match(lines[-1]):
        room_detail = lines.pop()
    teachers, extras = [], []
    for ln in lines:
        if not teachers and not extras and not TEACHER_RE.match(ln):
            title.append(ln)                       # suite d'un titre long sur 2 lignes
        elif TEACHER_RE.match(ln) and not extras:
            teachers.append(ln)
        else:
            extras.append(ln)
    m = ROOM_CODE_RE.match(room_detail)
    room = m.group(1).replace(" ", "") if m else room_detail
    return " ".join(title).strip(), " / ".join(teachers), room, room_detail, " ; ".join(extras)


# ----------------------------------------------------------------------------- point d'entrée
def parse_week(png: bytes, monday: date, debug_path: str | Path | None = None) -> list[Course]:
    """Analyse l'image d'une semaine. Renvoie [] si la grille est valide mais vide (semaine sans
    cours, par ex. en entreprise) ; lève ParseError si l'image n'a pas pu être interprétée."""
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ParseError("Image illisible (ce n'est pas un PNG valide).")
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    header_top, grid_top, grid_bottom, bounds = _grid_geometry(gray)
    n_rows = len(SLOTS)
    row_h = (grid_bottom - grid_top) / n_rows
    dates = _read_dates(gray, header_top, grid_top, bounds, monday)
    log.info("Image %dx%d | colonnes : %s | créneaux de %.1f px",
             W, H, [d.strftime("%d/%m") for d in dates], row_h)

    blocks, colored_ratio = _find_blocks(img, grid_top, grid_bottom, bounds[0], bounds[-1])
    log.info("%d bloc(s) de cours détecté(s)", len(blocks))
    if not blocks and colored_ratio > 0.005:
        raise ParseError(f"Zones colorées ({colored_ratio:.1%}) mais aucun bloc reconnu.")

    courses: list[Course] = []
    annotated = img.copy() if debug_path else None
    for rect in sorted(blocks, key=lambda r: (r[0], r[1])):
        x, y, w, h = rect
        cx = x + w / 2
        col = next((i for i in range(len(bounds) - 1) if bounds[i] <= cx < bounds[i + 1]), None)
        if col is None:
            continue
        start, end = _block_times(gray, rect, grid_top, row_h, n_rows)
        lines = _block_lines(img, rect, gray)
        title, teacher, room, room_detail, extra = _classify(lines)
        log.info("%s %s-%s | %s | %s | %s | %s   (OCR : %s)", dates[col].strftime("%a %d/%m"),
                 _to_time(start).strftime("%H:%M"), _to_time(end).strftime("%H:%M"),
                 title, teacher, room, extra, lines)
        if not title or end <= start:
            log.warning("bloc ignoré (texte ou heures illisibles) : %s", lines)
            continue
        courses.append(Course(dates[col], _to_time(start), _to_time(end), title, teacher, room,
                              room_detail, extra, lines))
        if annotated is not None:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(annotated, f"{_to_time(start):%H:%M}-{_to_time(end):%H:%M}", (x + 40, y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    if annotated is not None:
        for bx in bounds:
            cv2.line(annotated, (bx, header_top), (bx, grid_bottom), (255, 0, 0), 1)
        for r in range(n_rows + 1):
            yy = int(round(grid_top + r * row_h))
            cv2.line(annotated, (bounds[0], yy), (bounds[-1], yy), (0, 160, 0), 1)
        Path(debug_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), annotated)

    uniq = {(c.day, c.start, c.end, c.subject, c.teacher, c.room, c.extra): c for c in courses}
    return sorted(uniq.values(), key=lambda c: (c.day, c.start, c.subject, c.room))
