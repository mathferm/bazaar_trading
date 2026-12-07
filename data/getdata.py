#!/usr/bin/env python3
"""Historique Bazaar SkyCofl avec carnet d'ordres (compte Premium+).

Usage :
    pip install requests pandas python-dotenv
    créer un fichier .env à côté du script : SKYCOFL_TOKEN=votre_token
    python skycofl_bazaar.py                    # tous les items de ITEMS
    python skycofl_bazaar.py RECOMBOBULATOR_3000  # un seul item

Résultats :
    books/{TAG}_{début}_{fin}.csv.gz  tous les relevés, avec asks et bids en JSON
    csv/{TAG}_5min.csv                prix et variations au pas de 5 minutes

Source des données : SkyCofl (https://sky.coflnet.com/data)
"""
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
BASE = "https://sky.coflnet.com/api"
ITEMS = [
    "RECOMBOBULATOR_3000",
    "GRAND_EXP_BOTTLE",
    "STOCK_OF_STONKS",
    "PURPLE_CANDY",
    "GRIFFIN_FEATHER",
    "ENCHANTED_NETHER_STALK",
    "ENCHANTED_DIAMOND_BLOCK",
    "FINE_JADE_GEM",
    "ENCHANTED_BLAZE_POWDER",
    "WORM_MEMBRANE",
]
# Fin fixée à une date qui renvoie des données (les dates très récentes sont vides)
END = pd.Timestamp("2026-10-25", tz="UTC")
START = END - pd.DateOffset(years=3)
CHUNK_DAYS = 90   # taille d'une tranche (aucun maximum documenté)
PAUSE = 301       # carnet complet = 3 unités, quota de 5 unités par 5 minutes
RAW = HERE / "raw_full"
BOOKS = HERE / "books"
OUT = HERE / "csv"


def read_token():
    load_dotenv(HERE / ".env", override=True, encoding="utf-8-sig")
    return os.environ.get("SKYCOFL_TOKEN", "").strip()


def chunks():
    a = START
    while a < END:
        b = min(a + pd.Timedelta(days=CHUNK_DAYS), END)
        yield a, b
        a = b


def read_zip(source):
    with zipfile.ZipFile(source) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".json"))
        return json.loads(z.read(name))


def download(tag, start, end):
    """Renvoie les relevés d'une tranche. Un résultat vide n'est pas conservé."""
    path = RAW / f"{tag}_{start:%Y%m%d}_{end:%Y%m%d}.zip"
    if path.exists():
        return read_zip(path)
    url = f"{BASE}/bazaar/{tag}/export"
    params = {
        "start": f"{start:%Y-%m-%dT%H:%M:%SZ}",
        "end": f"{end:%Y-%m-%dT%H:%M:%SZ}",
        "fullOrderBook": "true",
    }
    attempt = 0
    while attempt < 5:
        try:
            r = requests.get(url, params=params, timeout=900,
                             headers={"Authorization": f"Bearer {read_token()}"})
        except requests.RequestException as exc:
            attempt += 1
            print(f"  erreur réseau ({exc}), nouvel essai dans {PAUSE} s")
            time.sleep(PAUSE)
            continue
        if r.status_code in (401, 403):
            print(f"  accès refusé ({r.status_code}) {r.text[:300]}")
            if input("  Mettez à jour le token dans .env puis Entrée (q pour arrêter) : ").strip() == "q":
                sys.exit("Arrêt. Relancez le script pour reprendre.")
            time.sleep(PAUSE)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            attempt += 1
            retry = r.headers.get("Retry-After", "")
            wait = int(retry) + 1 if retry.isdigit() else PAUSE
            print(f"  HTTP {r.status_code}, attente de {wait} s (essai {attempt}/5)")
            time.sleep(wait)
            continue
        if r.status_code != 200:
            sys.exit(f"HTTP {r.status_code} : {r.text[:300]}")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        if not zipfile.is_zipfile(tmp):
            sys.exit(f"La réponse n'est pas un ZIP, voir {tmp}")
        rows = read_zip(tmp)
        if rows:
            tmp.replace(path)
        else:
            tmp.unlink()
        time.sleep(PAUSE)
        return rows
    sys.exit("Échec après 5 essais. Relancez plus tard (ou réduisez CHUNK_DAYS).")


def to_frame(rows):
    """Un relevé par ligne. Attention aux noms de l'API :
    buyOrders = offres de vente (asks), sellOrders = ordres d'achat (bids)."""
    records = []
    for row in rows:
        rec = {k: v for k, v in row.items() if k not in ("buyOrders", "sellOrders")}
        asks = row.get("buyOrders") or []
        bids = row.get("sellOrders") or []
        rec["best_ask"] = min((o["pricePerUnit"] for o in asks), default=None)
        rec["best_bid"] = max((o["pricePerUnit"] for o in bids), default=None)
        for name, book in (("asks", asks), ("bids", bids)):
            # format compact : [prix, quantité, nombre d'ordres]
            rec[name] = json.dumps([[o["pricePerUnit"], o["amount"], o["orders"]] for o in book],
                                   separators=(",", ":"))
        records.append(rec)
    df = pd.DataFrame(records)
    df["timeStamp"] = pd.to_datetime(df["timeStamp"], utc=True, format="ISO8601")
    return df.rename(columns={"timeStamp": "timestamp"}).sort_values("timestamp")


def to_5min(df):
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    df = df.resample("5min").last()   # dernier relevé de la tranche, trous laissés vides
    for col in ("buyPrice", "sellPrice"):
        df[f"{col}_variation"] = df[col].diff()
        df[f"{col}_variation_pct"] = df[col].pct_change(fill_method=None) * 100
    return df


def main():
    tags = sys.argv[1:] or ITEMS
    if not read_token():
        sys.exit(__doc__)
    for folder in (RAW, BOOKS, OUT):
        folder.mkdir(exist_ok=True)
    for tag in tags:
        light = []
        for start, end in chunks():
            print(f"{tag} : {start:%Y-%m-%d} -> {end:%Y-%m-%d}")
            rows = download(tag, start, end)
            if not rows:
                print("  ATTENTION : aucune donnée sur cette tranche")
                continue
            df = to_frame(rows)
            del rows
            first, last = df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
            print(f"  {len(df)} relevés, de {first:%Y-%m-%d %H:%M} à {last:%Y-%m-%d %H:%M}")
            if first - start > pd.Timedelta(days=2) or end - last > pd.Timedelta(days=2):
                print("  ATTENTION : la tranche n'est pas couverte en entier")
            df.to_csv(BOOKS / f"{tag}_{start:%Y%m%d}_{end:%Y%m%d}.csv.gz", index=False)
            light.append(df.drop(columns=["asks", "bids"]))
        if not light:
            print(f"{tag} : aucune donnée (vérifiez le tag)")
            continue
        out = OUT / f"{tag}_5min.csv"
        result = to_5min(pd.concat(light, ignore_index=True))
        result.to_csv(out)
        empty = result["buyPrice"].isna().sum()
        print(f"{out.name} : {len(result)} lignes, dont {empty} sans prix")


if __name__ == "__main__":
    main()