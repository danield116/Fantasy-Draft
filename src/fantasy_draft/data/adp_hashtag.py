from __future__ import annotations

import csv
import re
from pathlib import Path

TEAMS = (
    "ATL|BOS|BKN|BRK|CHA|CHI|CLE|DAL|DEN|DET|GS|GSW|HOU|IND|LAC|LAL|MEM|"
    "MIA|MIL|MIN|NO|NOP|NY|NYK|OKC|ORL|PHI|PHO|PHX|POR|SA|SAS|SAC|TOR|UTA|WAS|WSH"
)
POS = "PG|SG|SF|PF|C"
ROW_RE = re.compile(
    rf"(?P<name>[A-Z][A-Za-z'.\-]+(?:\s+[A-Z][A-Za-z'.\-]+){{0,4}})\s+"
    rf"(?P<team>{TEAMS})\s+"
    rf"(?P<ypos>(?:{POS})(?:\s+(?:{POS})){{0,3}})\s+"
    rf"(?P<yadp>\d+\.\d+)\s+(?P<yord>\d{{1,3}})\s+"
    rf"(?P<epos>(?:{POS})(?:\s+(?:{POS})){{0,3}})\s+"
    rf"(?P<eadp>\d+\.\d+)\s+(?P<eord>\d{{1,3}})",
)
NAME_FIX = {
    "Shai GilgeousAlexander": "Shai Gilgeous-Alexander",
    "Shai Gilgeous Alexander": "Shai Gilgeous-Alexander",
}
_JUNK = re.compile(
    r"watch|edition|keep|hold|cut|calculate|updated|players|western|conference|now",
    re.I,
)
_DROP_PREFIX = {
    "POS",
    "ADP",
    "ORDER",
    "NAME",
    "TEAM",
    "YAHOO",
    "ESPN",
    "BLEND",
    "RAW",
    "DATA",
    "PG",
    "SG",
    "SF",
    "PF",
    "C",
    "P",
    "S",
}


def extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pip install pypdf  (needed to parse the Hashtag ADP PDF)") from exc
    reader = PdfReader(str(pdf_path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts)


def _clean_name(name: str) -> str:
    parts = [p for p in name.split() if p.upper() not in _DROP_PREFIX]
    name = " ".join(parts).strip()
    return NAME_FIX.get(name, name)


def parse_adp_text(text: str) -> list[dict]:
    collapsed = re.sub(r"-\n\s*", "-", text)
    collapsed = re.sub(r"\n", " ", collapsed)
    collapsed = re.sub(r"\s+", " ", collapsed)
    rows: list[dict] = []
    seen: set[str] = set()
    for match in ROW_RE.finditer(collapsed):
        name = _clean_name(match.group("name").strip())
        name = _JUNK.sub(" ", name)
        name = " ".join(name.split())
        if len(name.split()) < 2:
            continue
        if name.lower() in seen:
            continue
        if name.split()[0] in {"Updated", "Calculate", "Order", "Name", "Yahoo", "Keep"}:
            continue
        seen.add(name.lower())
        espn_pos = match.group("epos").split()
        yahoo_pos = match.group("ypos").split()
        positions = espn_pos or yahoo_pos
        rows.append(
            {
                "name": name,
                "team": match.group("team"),
                "positions": "|".join(positions),
                "primary": positions[0],
                "espn_adp": float(match.group("eadp")),
                "espn_rank": int(match.group("eord")),
                "yahoo_adp": float(match.group("yadp")),
                "yahoo_rank": int(match.group("yord")),
            }
        )
    rows.sort(key=lambda r: r["espn_adp"])
    return rows


def ingest_adp_pdf(pdf_path: str | Path, out_csv: str | Path) -> Path:
    pdf_path = Path(pdf_path)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = parse_adp_text(extract_pdf_text(pdf_path))
    if not rows:
        raise RuntimeError(f"No ADP rows parsed from {pdf_path}")
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["name", "team", "positions", "primary", "espn_adp", "espn_rank", "yahoo_adp", "yahoo_rank"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return out_csv
