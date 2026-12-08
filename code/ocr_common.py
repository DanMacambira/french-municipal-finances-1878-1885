"""Frozen OCR v3 conventions and strict numerical parsing.

Do not use the strict parser as a replacement for the distinct legacy layout
parser: their accepted formats differ by design.
"""
from __future__ import annotations
import csv
import json
import re
import unicodedata
import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

CORE = ('population', 'superficie_hectares', 'revenus_annuels_francs',
        'valeur_centime_francs', 'centimes_total')
YEARS = tuple(range(1878, 1886))
RESERVED = {1881, 1885}
BASE = Path('derived/situation_financiere')
EXP = BASE / 'experiment_ocr_v3'
INTEGER = re.compile(r'(?:\d+|\d{1,3}(?:,\s*\d{3})+|\d{1,3}(?: \d{3})+)\Z')
DECIMAL = re.compile(r'\d+(?:[,.]\s*\d{1,2})?\Z')
HEADING = re.compile(r'\b(?:TOTAL|TOTAUX|REPORT|REPORTER|CANTON|ARRONDISSEMENT|POPULATION|NOMS)\b', re.I)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def numeric(value, i, raw):
    s = str(value).strip().replace('\u00a0', ' ').replace('\u202f', ' ')
    if not s:
        return None
    if raw:
        if i == 3:
            if not DECIMAL.fullmatch(s): return None
            s = s.replace(',', '.').replace(' ', '')
        else:
            if not INTEGER.fullmatch(s): return None
            s = s.replace(',', '').replace(' ', '')
    try:
        v = Decimal(s)
        if not v.is_finite() or v < 0: return None
        if i != 3 and v != v.to_integral_value(): return None
        if i in (0, 1) and v <= 0: return None
        return format(v.normalize(), 'f')
    except (InvalidOperation, ValueError):
        return None


def core(row, raw=False, legacy_raw=False):
    names = ([f'raw_col_{i:02}' for i in range(2, 7)] if legacy_raw else
             [k + ('_raw' if raw else '') for k in CORE])
    return tuple(numeric(row.get(k, ''), i, raw or legacy_raw) for i, k in enumerate(names))


def fingerprint(row):
    k = core(row)
    return k[:2] if None not in k[:2] else None


def regime(y): return 0 if y <= 1882 else 1


def normalize_canton(s):
    s = ''.join(c for c in unicodedata.normalize('NFKD', s.upper()) if not unicodedata.combining(c))
    words = re.findall(r'[A-Z0-9]+', s)
    return ' '.join({'LEZ':'LES', 'ST':'SAINT', 'STE':'SAINTE'}.get(w,w) for w in words)


def panel_key(r): return (int(r['year']), int(r['pdf_page']), r['side'], r['panel'])


def unique_list(items): return sorted(set(x for x in items if x))


def js(items): return json.dumps(items, ensure_ascii=False, sort_keys=True)



def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
