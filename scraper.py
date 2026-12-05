#!/usr/bin/env python3
"""
scraper.py – génère edt.ics à partir du portail PRONOTE Campus du Pôle Alternance Formation.

Fonctionnement (d'après la structure réelle de la page /<année>/diplomes.htm) :
  * « Choisir une promotion »  = <select> natif dans #bandeauRessource  -> select_option
  * « Choisir la période »     = <select> natif dans #bandeauPeriode    -> select_option
  * la grille de la semaine    = une IMAGE PNG dans #grille             -> téléchargée puis lue
                                 par grid_parser.py (OpenCV + Tesseract)
Une semaine sans aucun cours (ex. en entreprise) donne une grille vide : ses anciens cours sont retirés.

Les cours sont conservés dans data/events.json : les semaines passées restent dans edt.ics,
les semaines re-scrapées remplacent les anciennes (cours déplacés ou supprimés pris en compte).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time as _time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from playwright.sync_api import Page, sync_playwright

from grid_parser import Course, ParseError, parse_week

# ----------------------------------------------------------------------------- configuration
BASE_URL = "https://edt.groupemontroland.fr"
PROMOTION = os.getenv("PROMOTION", "SIO1")
WEEKS_AHEAD = int(os.getenv("WEEKS_AHEAD", "2"))      # semaine en cours + N suivantes
OUTPUT_ICS = Path("edt.ics")
STORE_PATH = Path("data/events.json")
DEBUG_DIR = Path("debug")
CAL_NAME = f"Emploi du temps {PROMOTION}"
TZ = ZoneInfo("Europe/Paris")
UID_DOMAIN = "edt-sio1"
VIEWPORT = {"width": 1280, "height": 800}

log = logging.getLogger("scraper")

MONTHS = {
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11,
    "décembre": 12, "decembre": 12,
}
_M = "|".join(MONTHS)
# « du 7 au 12 décembre 2026 », « du 31 août au 5 septembre 2026 »,
# « du 28 décembre 2026 au 2 janvier 2027 », « du 26 avril au 1 mai 2027 »
LABEL_RE = re.compile(
    rf"du\s+(\d{{1,2}})(?:er)?(?:\s+({_M}))?(?:\s+(\d{{4}}))?\s+au\s+(\d{{1,2}})(?:er)?\s+({_M})\s+(\d{{4}})",
    re.I,
)


@dataclass
class Week:
    value: str      # ex. D0000000063S0000000004000
    label: str      # ex. « du 7 au 12 décembre 2026 »
    start: date
    end: date


def parse_week_label(label: str) -> tuple[date, date] | None:
    m = LABEL_RE.search(label)
    if not m:
        return None
    d1, m1, y1, d2, m2, y2 = m.groups()
    end_month, end_year = MONTHS[m2.lower()], int(y2)
    start_month = MONTHS[m1.lower()] if m1 else end_month
    start_year = int(y1) if y1 else (end_year - 1 if start_month > end_month else end_year)
    return date(start_year, start_month, int(d1)), date(end_year, end_month, int(d2))


# ----------------------------------------------------------------------------- Playwright
def open_planning(page: Page) -> None:
    """Ouvre la page d'accueil puis le lien « accès direct Promotion … » (…/diplomes.htm)."""
    page.goto(BASE_URL, wait_until="load")
    if page.locator("#bandeauRessource").count() == 0:
        links = page.eval_on_selector_all(
            "a[href]", "els => els.map(e => ({href: e.href, text: (e.textContent || '').trim()}))"
        )
        target = next((l["href"] for l in links if "diplomes.htm" in l["href"].lower()), None) \
            or next((l["href"] for l in links if "promotion" in l["text"].lower()), None)
        if not target:
            raise RuntimeError(f"Lien vers la page des promotions introuvable. Liens vus : {links}")
        log.info("Ouverture de %s", target)
        page.goto(target, wait_until="load")
    # le bandeau est construit en JavaScript (onload -> composerBandeauRessource)
    page.wait_for_selector("#bandeauRessource select")


def select_promotion(page: Page, name: str) -> str:
    sel = page.locator("#bandeauRessource select")
    labels = sel.evaluate("el => [...el.options].map(o => o.textContent.trim())")
    if name not in labels:
        raise RuntimeError(f"Promotion « {name} » introuvable. Disponibles : {labels}")
    sel.select_option(label=name)            # déclenche l'événement change -> composerBandeauPeriode
    code = sel.evaluate("el => el.value")
    # attend que la liste des périodes de cette promotion soit reconstruite
    page.wait_for_function(
        """code => {
            const s = document.querySelector('#bandeauPeriode select');
            return !!s && [...s.options].some(o => o.value.startsWith(code + 'S'));
        }""",
        arg=code,
    )
    log.info("Promotion %s sélectionnée (code %s)", name, code)
    return code


def read_weeks(page: Page, promo_code: str) -> list[Week]:
    opts = page.locator("#bandeauPeriode select").evaluate(
        "el => [...el.options].map(o => ({value: o.value, text: o.textContent.trim()}))"
    )
    weeks = []
    for o in opts:
        if not o["value"].startswith(promo_code + "S"):
            continue
        dates = parse_week_label(o["text"])
        if dates is None:
            log.warning("Libellé de période non reconnu : %r", o["text"])
            continue
        start = dates[0] - timedelta(days=dates[0].weekday())   # lundi de la semaine
        weeks.append(Week(o["value"], o["text"], start, dates[1]))
    weeks.sort(key=lambda w: w.start)
    if not weeks:
        raise RuntimeError("Aucune période trouvée dans le sélecteur.")
    return weeks


def pick_weeks(weeks: list[Week], today: date, ahead: int) -> list[Week]:
    """Semaine en cours (ou la prochaine si on est dimanche) + `ahead` semaines suivantes."""
    idx = next((i for i, w in enumerate(weeks) if w.end >= today), None)
    if idx is None:
        log.warning("Aucune semaine à venir dans le planning publié.")
        return []
    return weeks[idx : idx + 1 + ahead]


def fetch_week_image(page: Page, week: Week) -> bytes:
    """Choisit la période dans le <select> puis télécharge l'image de la grille."""
    page.locator("#bandeauPeriode select").select_option(value=week.value)  # -> composerGrille
    page.wait_for_function(
        "code => { const i = document.querySelector('#grille img'); return !!i && i.src.includes(code); }",
        arg=week.value,
    )
    src = page.eval_on_selector("#grille img", "i => i.src")
    resp = page.context.request.get(src)
    if not resp.ok:
        raise RuntimeError(f"Téléchargement de {src} : HTTP {resp.status}")
    body = resp.body()
    if not body.startswith(b"\x89PNG"):
        raise RuntimeError(f"{src} n'est pas un PNG ({len(body)} octets).")
    log.info("Image %s : %d octets", src.rsplit("/", 1)[-1], len(body))
    return body


# ----------------------------------------------------------------------------- stockage / fusion
def load_store() -> dict:
    if STORE_PATH.exists():
        data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        data.setdefault("events", [])
        data.setdefault("image_hashes", {})
        return data
    return {"version": 1, "image_hashes": {}, "events": []}


def save_store(store: dict) -> None:
    store["events"].sort(key=lambda e: (e["date"], e["start"], e["subject"], e["uid"]))
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STORE_PATH.write_text(json.dumps(store, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def make_uid(day: date, start: str, subject: str, nth: int = 0) -> str:
    """UID déterministe : date + heure de début + matière (nth distingue deux cours identiques)."""
    slug = re.sub(r"[^a-z0-9]+", "", subject.lower())
    key = f"{day.isoformat()}|{start}|{slug}" + (f"|{nth}" if nth else "")
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:32] + f"@{UID_DOMAIN}"


def replace_week(store: dict, week: Week, courses: list[Course], now_iso: str) -> None:
    lo, hi = week.start.isoformat(), week.end.isoformat()
    old = [e for e in store["events"] if lo <= e["date"] <= hi]
    old_by_uid = {e["uid"]: e for e in old}
    seen: dict[tuple, int] = {}
    fresh = []
    for c in courses:
        start, end = f"{c.start:%H:%M}", f"{c.end:%H:%M}"
        k = (c.day, start, re.sub(r"[^a-z0-9]+", "", c.subject.lower()))
        nth = seen.get(k, 0)
        seen[k] = nth + 1
        rec = {"uid": make_uid(c.day, start, c.subject, nth), "date": c.day.isoformat(),
               "start": start, "end": end, "subject": c.subject, "teacher": c.teacher, "room": c.room,
               "extra": c.extra}
        prev = old_by_uid.get(rec["uid"])
        same = prev and all(prev.get(f) == rec[f] for f in ("end", "subject", "teacher", "room", "extra"))
        rec["updated"] = prev["updated"] if same else now_iso      # DTSTAMP stable -> pas de commit inutile
        fresh.append(rec)
    old_ids = {id(e) for e in old}
    store["events"] = [e for e in store["events"] if id(e) not in old_ids] + fresh


# ----------------------------------------------------------------------------- ICS (RFC 5545)
VTIMEZONE = [
    "BEGIN:VTIMEZONE", "TZID:Europe/Paris",
    "BEGIN:DAYLIGHT", "TZOFFSETFROM:+0100", "TZOFFSETTO:+0200", "TZNAME:CEST",
    "DTSTART:19700329T020000", "RRULE:FREQ=YEARLY;BYMONTH=3;BYDAY=-1SU", "END:DAYLIGHT",
    "BEGIN:STANDARD", "TZOFFSETFROM:+0200", "TZOFFSETTO:+0100", "TZNAME:CET",
    "DTSTART:19701025T030000", "RRULE:FREQ=YEARLY;BYMONTH=10;BYDAY=-1SU", "END:STANDARD",
    "END:VTIMEZONE",
]


def ics_escape(text: str) -> str:
    return (text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
            .replace("\r\n", "\\n").replace("\n", "\\n"))


def fold(line: str) -> list[str]:
    """Replie une ligne à 75 octets maximum (sans couper un caractère UTF-8)."""
    out, cur, size, limit = [], "", 0, 75
    for ch in line:
        n = len(ch.encode("utf-8"))
        if size + n > limit:
            out.append(cur)
            cur, size, limit = " " + ch, 1 + n, 75
        else:
            cur += ch
            size += n
    out.append(cur)
    return out


def build_ics(events: list[dict]) -> bytes:
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//edt-sio1//PRONOTE Campus scraper//FR",
        "CALSCALE:GREGORIAN", "METHOD:PUBLISH",
        f"X-WR-CALNAME:{ics_escape(CAL_NAME)}", "X-WR-TIMEZONE:Europe/Paris", *VTIMEZONE,
    ]
    for e in sorted(events, key=lambda e: (e["date"], e["start"], e["subject"], e["uid"])):
        day = e["date"].replace("-", "")
        desc = [f"Professeur : {e['teacher']}" if e["teacher"] else "",
                f"Groupe : {e['extra']}" if e.get("extra") else ""]
        lines += [
            "BEGIN:VEVENT",
            f"UID:{e['uid']}",
            f"DTSTAMP:{e['updated']}",
            f"LAST-MODIFIED:{e['updated']}",
            f"DTSTART;TZID=Europe/Paris:{day}T{e['start'].replace(':', '')}00",
            f"DTEND;TZID=Europe/Paris:{day}T{e['end'].replace(':', '')}00",
            f"SUMMARY:{ics_escape(e['subject'])}",
        ]
        if e["room"]:
            lines.append(f"LOCATION:{ics_escape(e['room'])}")
        if any(desc):
            lines.append(f"DESCRIPTION:{ics_escape(chr(10).join(d for d in desc if d))}")
        lines += ["STATUS:CONFIRMED", "TRANSP:OPAQUE", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    folded = [seg for ln in lines for seg in fold(ln)]
    return ("\r\n".join(folded) + "\r\n").encode("utf-8")


# ----------------------------------------------------------------------------- programme principal
def dump_failure(page: Page) -> None:
    try:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(DEBUG_DIR / "erreur_page.png"), full_page=True)
        (DEBUG_DIR / "erreur_page.html").write_text(page.content(), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def run(promotion: str, ahead: int, force: bool) -> int:
    store = load_store()
    now_iso = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    today = datetime.now(TZ).date()
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    done = 0

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport=VIEWPORT, locale="fr-FR", timezone_id="Europe/Paris")
        page = context.new_page()
        page.set_default_timeout(30_000)
        try:
            open_planning(page)
            code = select_promotion(page, promotion)
            targets = pick_weeks(read_weeks(page, code), today, ahead)
            log.info("Semaines à traiter : %s", [w.label for w in targets])

            for week in targets:
                try:
                    for attempt in (1, 2, 3):
                        try:
                            png = fetch_week_image(page, week)
                            break
                        except Exception as exc:  # noqa: BLE001
                            if attempt == 3:
                                raise
                            log.warning("Essai %d/3 échoué (%s) – nouvelle tentative", attempt, exc)
                            _time.sleep(2)
                    (DEBUG_DIR / f"{week.value}.png").write_bytes(png)
                    sha = hashlib.sha256(png).hexdigest()
                    has_events = any(week.start.isoformat() <= e["date"] <= week.end.isoformat()
                                     for e in store["events"])
                    if not force and has_events and store["image_hashes"].get(week.value) == sha:
                        log.info("%s : image inchangée, analyse ignorée", week.label)
                        done += 1
                        continue
                    try:
                        courses = parse_week(png, week.start, DEBUG_DIR / f"{week.value}_annotee.png")
                    except ParseError as exc:
                        log.error("%s : image non interprétée (%s) – ancien contenu conservé.", week.label, exc)
                        continue
                    replace_week(store, week, courses, now_iso)   # liste vide = semaine sans cours
                    store["image_hashes"][week.value] = sha
                    log.info("%s : %d cours%s", week.label, len(courses),
                             "" if courses else " (semaine sans cours)")
                    done += 1
                except Exception as exc:  # noqa: BLE001
                    log.error("%s : échec (%s)", week.label, exc)
        except Exception as exc:  # noqa: BLE001
            log.error("Échec : %s", exc)
            dump_failure(page)
            return 1
        finally:
            browser.close()

    if done == 0:
        log.error("Aucune semaine traitée : edt.ics n'est pas modifié.")
        return 1
    save_store(store)
    OUTPUT_ICS.write_bytes(build_ics(store["events"]))
    log.info("%s écrit : %d événements", OUTPUT_ICS, len(store["events"]))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--promotion", default=PROMOTION)
    ap.add_argument("--weeks-ahead", type=int, default=WEEKS_AHEAD)
    ap.add_argument("--force", action="store_true", default=os.getenv("FORCE") == "1",
                    help="ré-analyser les images même si elles n'ont pas changé")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    sys.exit(run(args.promotion, args.weeks_ahead, args.force))
