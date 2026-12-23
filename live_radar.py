import csv
import email.utils
import hashlib
import html
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from config import BotConfig

REQ_HEADERS = {"User-Agent": "ai-crypto-evolution-lab-radar/2.0"}

NEWS_FEEDS: List[Tuple[str, str]] = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("CryptoSlate", "https://cryptoslate.com/feed/"),
    ("BitcoinMagazine", "https://bitcoinmagazine.com/feed"),
]

# Columns match data_loader._align_news_csv_causal() directly
NEWS_COLS = ["timestamp", "symbol", "sentiment", "shock", "source", "id", "title"]

ORDERBOOK_COLS = [
    "timestamp", "symbol", "source", "best_bid", "best_ask", "mid_price",
    "spread_bps", "bid_usd_top5", "ask_usd_top5", "imb_top5",
    "bid_usd_top20", "ask_usd_top20", "imb_top20",
    "microprice_skew_bps", "wall_bid_usd", "wall_bid_px",
    "wall_ask_usd", "wall_ask_px", "wall_ratio",
]

INDICATORS_COLS = [
    "timestamp", "symbol", "source",
    "last_price", "mark_price", "index_price", "basis_pct",
    "funding_rate", "funding_annual_pct",
    "open_interest", "open_interest_usd", "oi_change_1h_pct", "oi_change_24h_pct",
    "volume_24h_usd", "price_change_1h_pct", "price_change_24h_pct", "realized_vol_24h_pct",
    "long_short_ratio", "taker_buy_ratio", "taker_delta_usd",
    "ob_spread_bps", "ob_imb_top5", "ob_imb_top20", "ob_wall_ratio", "ob_microprice_skew_bps",
    "fng_value", "btc_dominance_pct", "eth_dominance_pct", "total_mcap_24h_pct", "btc_mempool_fee_sat",
    "news_sentiment", "news_macro_sentiment", "news_shock",
    "composite_radar_score",
]

_BULL_KW = {
    "etf approved": 2.2, "approval": 1.1, "inflow": 1.3, "inflows": 1.3,
    "rate cut": 1.7, "dovish": 1.2, "all-time high": 1.4, "ath": 1.0,
    "breakout": 0.9, "surge": 0.8, "rally": 0.8, "adoption": 1.0,
    "accumulation": 1.1, "institutional": 0.9, "upgrade": 0.9,
    "partnership": 0.7, "treasury buy": 1.2, "stimulus": 1.3,
    "dismissed": 1.1, "settled": 0.5, "record high": 1.2, "reserve": 0.8,
}
_BEAR_KW = {
    "hack": -2.5, "hacked": -2.5, "exploit": -2.4, "drained": -2.3,
    "rug pull": -2.5, "insolvent": -2.6, "bankruptcy": -2.6, "bankrupt": -2.6,
    "depeg": -2.4, "outage": -1.9, "halted": -2.0, "suspended": -1.7,
    "delist": -1.8, "delisted": -1.8, "sec lawsuit": -2.0, "lawsuit": -1.3,
    "ban": -1.8, "banned": -1.8, "crackdown": -1.5, "outflow": -1.2,
    "outflows": -1.2, "rate hike": -1.8, "hawkish": -1.3,
    "liquidation": -1.2, "liquidations": -1.2, "crash": -1.4,
    "plunge": -1.2, "dump": -1.1, "investigation": -1.2,
    "tariff": -1.0, "war": -1.4, "sanction": -1.4, "subpoena": -1.5,
}
_SHOCK_KW = (
    "hack", "hacked", "exploit", "drained", "insolvent", "bankrupt",
    "bankruptcy", "depeg", "outage", "halted", "sec lawsuit", "emergency",
)
_MACRO_KW = ("fed", "fomc", "cpi", "inflation", "powell", "interest rate", "treasury", "tariff", "gdp", "jobs report")
_ASSET_KW: Dict[str, Tuple[str, ...]] = {
    "BTCUSDT": ("bitcoin", "btc", "spot btc", "microstrategy", "strategy"),
    "ETHUSDT": ("ethereum", "eth", "ether", "vitalik", "l2", "blob"),
    "SOLUSDT": ("solana", "sol", "jupiter", "phantom", "raydium"),
}


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None or val == "":
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _r(val: Optional[float], digits: int = 4) -> Optional[float]:
    return round(val, digits) if val is not None and math.isfinite(val) else None


def _get_json(url: str, params: Optional[Dict[str, Any]] = None, timeout: int = 10) -> Optional[Any]:
    try:
        resp = requests.get(url, params=params, headers=REQ_HEADERS, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _parse_pub_dt(raw: str, fallback: datetime) -> datetime:
    if not raw:
        return fallback
    txt = raw.strip()
    try:
        dt = email.utils.parsedate_to_datetime(txt)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except Exception:
        return fallback


def _score_headline(title: str) -> Tuple[float, bool]:
    txt = re.sub(r"\s+", " ", title.lower())
    score = 0.0
    for kw, w in _BULL_KW.items():
        if kw in txt:
            score += w
    for kw, w in _BEAR_KW.items():
        if kw in txt:
            score += w
    is_shock = any(kw in txt for kw in _SHOCK_KW)
    norm = max(-1.0, min(1.0, score / 2.5))
    return round(norm, 4), is_shock


def _parse_feed_entries(xml_bytes: bytes, source_name: str, now_utc: datetime, max_items: int = 30) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return items

    for elem in root.iter():
        if _local_tag(elem.tag) not in ("item", "entry"):
            continue
        title = ""
        pub_raw = ""
        for ch in elem:
            lt = _local_tag(ch.tag)
            if lt == "title" and not title:
                title = html.unescape((ch.text or "").strip())
            elif lt in ("pubdate", "published", "updated") and not pub_raw:
                pub_raw = (ch.text or "").strip()
        if not title:
            continue
        pub_dt = _parse_pub_dt(pub_raw, now_utc)
        age_h = (now_utc - pub_dt).total_seconds() / 3600.0
        if age_h < -2.0 or age_h > 96.0:
            continue
        items.append({"source": source_name, "dt": pub_dt, "title": re.sub(r"\s+", " ", title)[:220]})
        if len(items) >= max_items:
            break
    return items


def _ensure_csv_header(path: str, cols: List[str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(cols)


def _append_and_cap_csv(path: str, cols: List[str], rows: List[Dict[str, Any]], max_rows: int) -> None:
    _ensure_csv_header(path, cols)
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    for c in cols:
        if c not in new_df.columns:
            new_df[c] = ""
    new_df = new_df[cols]
    try:
        old_df = pd.read_csv(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    except Exception:
        combined = new_df
    combined = combined.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    if len(combined) > max_rows:
        combined = combined.iloc[-max_rows:].reset_index(drop=True)
    combined.to_csv(path, index=False)


def collect_and_persist_news(
    symbols: List[str],
    news_csv_path: str,
    now_utc: datetime,
    max_news_rows: int = 30000,
) -> Dict[str, Any]:
    _ensure_csv_header(news_csv_path, NEWS_COLS)
    existing_ids = set()
    existing_rows: List[Dict[str, Any]] = []
    try:
        with open(news_csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rid = str(row.get("id", "")).strip()
                if not rid:
                    key_src = f"{row.get('symbol','')}|{str(row.get('title','')).lower().strip()}"
                    rid = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:16]
                    row["id"] = rid
                existing_ids.add(rid)
                existing_rows.append(row)
    except Exception:
        pass

    feeds_ok: List[str] = []
    new_rows: List[Dict[str, Any]] = []

    for feed_name, url in NEWS_FEEDS:
        try:
            r = requests.get(url, headers=REQ_HEADERS, timeout=10)
            if r.status_code != 200:
                continue
            entries = _parse_feed_entries(r.content, feed_name, now_utc)
            if not entries:
                continue
            feeds_ok.append(feed_name)
            for it in entries:
                sent, is_shock = _score_headline(it["title"])
                low = it["title"].lower()
                is_macro = any(k in low for k in _MACRO_KW)
                matched: List[str] = []
                for sym in symbols:
                    kws = _ASSET_KW.get(sym, (sym.replace("USDT", "").lower(),))
                    if any(re.search(rf"\b{re.escape(k)}\b", low) for k in kws):
                        matched.append(sym)
                targets = matched if matched else (["ALL"] if (is_macro or abs(sent) >= 0.25 or is_shock) else [])
                if not targets:
                    continue
                ts_str = it["dt"].strftime("%Y-%m-%d %H:%M:%S+00:00")
                for tgt in targets:
                    h_key = f"{tgt}|{re.sub(r'[^a-z0-9]+', ' ', low).strip()}"
                    rid = hashlib.sha1(h_key.encode("utf-8")).hexdigest()[:16]
                    if rid in existing_ids:
                        continue
                    existing_ids.add(rid)
                    new_rows.append(
                        {
                            "timestamp": ts_str,
                            "symbol": tgt,
                            "sentiment": sent,
                            "shock": int(is_shock),
                            "source": feed_name,
                            "id": rid,
                            "title": it["title"],
                        }
                    )
        except Exception:
            continue

    all_rows = existing_rows + new_rows
    if all_rows:
        all_rows.sort(key=lambda r: str(r.get("timestamp", "")))
        if len(all_rows) > max_news_rows:
            all_rows = all_rows[-max_news_rows:]
        with open(news_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=NEWS_COLS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)

    # Compute strictly recency-decayed sentiment from archived headlines (48h window, 12h half-life)
    per_sym_num = {s: 0.0 for s in symbols}
    per_sym_den = {s: 0.0 for s in symbols}
    per_sym_shock = {s: False for s in symbols}
    macro_num = 0.0
    macro_den = 0.0
    macro_shock = False
    recent_headlines: List[Dict[str, Any]] = []

    for row in reversed(all_rows):
        ts_raw = str(row.get("timestamp", ""))
        dt = _parse_pub_dt(ts_raw, now_utc)
        age_h = (now_utc - dt).total_seconds() / 3600.0
        if age_h > 48.0:
            break
        if age_h < -1.0:
            continue
        sent = _safe_float(row.get("sentiment")) or 0.0
        shock = bool(int(_safe_float(row.get("shock")) or 0))
        sym_tag = str(row.get("symbol", "ALL")).upper()
        decay = math.exp(-max(0.0, age_h) / 12.0)

        if sym_tag == "ALL":
            macro_num += sent * decay
            macro_den += decay
            if shock and age_h <= 8.0:
                macro_shock = True
        elif sym_tag in per_sym_num:
            per_sym_num[sym_tag] += sent * decay
            per_sym_den[sym_tag] += decay
            if shock and age_h <= 12.0:
                per_sym_shock[sym_tag] = True

        if len(recent_headlines) < 12 and (abs(sent) >= 0.2 or shock):
            recent_headlines.append(
                {
                    "age_h": round(max(0.0, age_h), 1),
                    "symbol": sym_tag,
                    "sentiment": round(sent, 3),
                    "shock": shock,
                    "source": row.get("source", ""),
                    "title": str(row.get("title", ""))[:160],
                }
            )

    macro_sent = round(max(-1.0, min(1.0, macro_num / macro_den)), 4) if macro_den > 1e-8 else 0.0
    sym_summary: Dict[str, Dict[str, Any]] = {}
    for s in symbols:
        own = (per_sym_num[s] / per_sym_den[s]) if per_sym_den[s] > 1e-8 else 0.0
        blended = max(-1.0, min(1.0, 0.7 * own + 0.3 * macro_sent))
        sym_summary[s] = {
            "sentiment": round(blended, 4),
            "shock": bool(per_sym_shock[s] or macro_shock),
        }

    return {
        "feeds_ok": feeds_ok,
        "new_articles_added": len(new_rows),
        "total_archive_rows": len(all_rows),
        "macro_sentiment": macro_sent,
        "macro_shock": macro_shock,
        "per_symbol": sym_summary,
        "recent_headlines": recent_headlines,
    }


def _analyze_orderbook(bids: List[Tuple[float, float]], asks: List[Tuple[float, float]]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "best_bid": None, "best_ask": None, "mid_price": None, "spread_bps": None,
        "bid_usd_top5": None, "ask_usd_top5": None, "imb_top5": None,
        "bid_usd_top20": None, "ask_usd_top20": None, "imb_top20": None,
        "microprice_skew_bps": None,
        "wall_bid_usd": None, "wall_bid_px": None,
        "wall_ask_usd": None, "wall_ask_px": None, "wall_ratio": None,
    }
    if not bids or not asks:
        return out
    bb_px, bb_sz = bids[0]
    ba_px, ba_sz = asks[0]
    mid = 0.5 * (bb_px + ba_px)
    if mid <= 0:
        return out

    out["best_bid"] = bb_px
    out["best_ask"] = ba_px
    out["mid_price"] = mid
    out["spread_bps"] = (ba_px - bb_px) / mid * 10000.0

    if (bb_sz + ba_sz) > 0:
        micro = (bb_px * ba_sz + ba_px * bb_sz) / (bb_sz + ba_sz)
        out["microprice_skew_bps"] = (micro - mid) / mid * 10000.0

    b5 = sum(p * q for p, q in bids[:5])
    a5 = sum(p * q for p, q in asks[:5])
    b20 = sum(p * q for p, q in bids[:20])
    a20 = sum(p * q for p, q in asks[:20])
    out["bid_usd_top5"] = b5
    out["ask_usd_top5"] = a5
    out["imb_top5"] = (b5 - a5) / (b5 + a5) if (b5 + a5) > 0 else 0.0
    out["bid_usd_top20"] = b20
    out["ask_usd_top20"] = a20
    out["imb_top20"] = (b20 - a20) / (b20 + a20) if (b20 + a20) > 0 else 0.0

    wall_b = max(bids[:20], key=lambda x: x[0] * x[1])
    wall_a = max(asks[:20], key=lambda x: x[0] * x[1])
    wb_usd, wa_usd = wall_b[0] * wall_b[1], wall_a[0] * wall_a[1]
    out["wall_bid_px"], out["wall_bid_usd"] = wall_b[0], wb_usd
    out["wall_ask_px"], out["wall_ask_usd"] = wall_a[0], wa_usd
    out["wall_ratio"] = (wb_usd / wa_usd) if wa_usd > 0 else None
    return out


def fetch_symbol_live_data(symbol: str, ts_str: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ind: Dict[str, Any] = {c: None for c in INDICATORS_COLS}
    ind["timestamp"] = ts_str
    ind["symbol"] = symbol
    ind["source"] = "unavailable"

    ob_row: Dict[str, Any] = {c: None for c in ORDERBOOK_COLS}
    ob_row["timestamp"] = ts_str
    ob_row["symbol"] = symbol
    ob_row["source"] = "unavailable"

    # 1. Primary: Bybit Linear V5 (works reliably from US GitHub Actions IPs)
    tj = _get_json("https://api.bybit.com/v5/market/tickers", {"category": "linear", "symbol": symbol})
    items = (tj or {}).get("result", {}).get("list", []) if isinstance(tj, dict) else []
    if items:
        it = items[0]
        ind["source"] = "bybit_linear"
        ind["last_price"] = _safe_float(it.get("lastPrice"))
        ind["mark_price"] = _safe_float(it.get("markPrice"))
        ind["index_price"] = _safe_float(it.get("indexPrice"))
        ind["funding_rate"] = _safe_float(it.get("fundingRate"))
        ind["open_interest"] = _safe_float(it.get("openInterest"))
        ind["open_interest_usd"] = _safe_float(it.get("openInterestValue"))
        ind["volume_24h_usd"] = _safe_float(it.get("turnover24h"))
        p24 = _safe_float(it.get("price24hPcnt"))
        ind["price_change_24h_pct"] = p24 * 100.0 if p24 is not None else None

        # Orderbook depth (top 50, metrics over top 5 and top 20)
        bj = _get_json("https://api.bybit.com/v5/market/orderbook", {"category": "linear", "symbol": symbol, "limit": 50})
        bres = (bj or {}).get("result", {}) if isinstance(bj, dict) else {}
        bids = [(float(x[0]), float(x[1])) for x in bres.get("b", []) if len(x) >= 2]
        asks = [(float(x[0]), float(x[1])) for x in bres.get("a", []) if len(x) >= 2]
        if bids and asks:
            ob_m = _analyze_orderbook(bids, asks)
            ob_row["source"] = "bybit_linear"
            ob_row.update(ob_m)

        # Open interest 1h & 24h deltas
        oij = _get_json(
            "https://api.bybit.com/v5/market/open-interest",
            {"category": "linear", "symbol": symbol, "intervalTime": "1h", "limit": 25},
        )
        oi_list = (oij or {}).get("result", {}).get("list", []) if isinstance(oij, dict) else []
        if len(oi_list) >= 2:
            oi_now = _safe_float(oi_list[0].get("openInterest"))
            oi_1h = _safe_float(oi_list[1].get("openInterest"))
            oi_24h = _safe_float(oi_list[-1].get("openInterest"))
            if oi_now and oi_1h and oi_1h > 0:
                ind["oi_change_1h_pct"] = (oi_now - oi_1h) / oi_1h * 100.0
            if oi_now and oi_24h and oi_24h > 0:
                ind["oi_change_24h_pct"] = (oi_now - oi_24h) / oi_24h * 100.0

        # Long/Short account ratio (1h)
        lsj = _get_json(
            "https://api.bybit.com/v5/market/account-ratio",
            {"category": "linear", "symbol": symbol, "period": "1h", "limit": 2},
        )
        ls_list = (lsj or {}).get("result", {}).get("list", []) if isinstance(lsj, dict) else []
        if ls_list:
            buy_r = _safe_float(ls_list[0].get("buyRatio"))
            sell_r = _safe_float(ls_list[0].get("sellRatio"))
            if buy_r is not None and sell_r is not None and sell_r > 0:
                ind["long_short_ratio"] = buy_r / sell_r

        # Recent 1h klines -> 1h return & realized 24h volatility
        kj = _get_json(
            "https://api.bybit.com/v5/market/kline",
            {"category": "linear", "symbol": symbol, "interval": "60", "limit": 26},
        )
        kl = (kj or {}).get("result", {}).get("list", []) if isinstance(kj, dict) else []
        if len(kl) >= 3:
            # Reverse to chronological order (oldest -> newest)
            closes = [float(x[4]) for x in reversed(kl) if len(x) >= 5 and float(x[4]) > 0]
            if len(closes) >= 3:
                ind["price_change_1h_pct"] = (closes[-1] - closes[-2]) / closes[-2] * 100.0
                rets = np.diff(np.log(np.array(closes[-25:], dtype=np.float64)))
                if len(rets) >= 5:
                    ind["realized_vol_24h_pct"] = float(np.std(rets, ddof=1) * math.sqrt(24.0) * 100.0)

        # Recent taker trade flow (last 200 trades)
        trj = _get_json(
            "https://api.bybit.com/v5/market/recent-trade",
            {"category": "linear", "symbol": symbol, "limit": 200},
        )
        tr_list = (trj or {}).get("result", {}).get("list", []) if isinstance(trj, dict) else []
        if tr_list:
            buy_usd = 0.0
            sell_usd = 0.0
            for tr in tr_list:
                px = _safe_float(tr.get("price")) or 0.0
                sz = _safe_float(tr.get("size")) or 0.0
                usd = px * sz
                if str(tr.get("side", "")).lower() == "buy":
                    buy_usd += usd
                else:
                    sell_usd += usd
            tot_usd = buy_usd + sell_usd
            if tot_usd > 0:
                ind["taker_buy_ratio"] = buy_usd / tot_usd
                ind["taker_delta_usd"] = buy_usd - sell_usd

    # 2. Fallback: OKX Swap V5
    if ind["last_price"] is None and symbol.endswith("USDT"):
        base = symbol[:-4]
        inst_id = f"{base}-USDT-SWAP"
        ot = _get_json("https://www.okx.com/api/v5/market/ticker", {"instId": inst_id})
        od = (ot or {}).get("data", []) if isinstance(ot, dict) else []
        if od:
            it = od[0]
            last = _safe_float(it.get("last"))
            op24 = _safe_float(it.get("open24h"))
            ind["source"] = "okx_swap"
            ind["last_price"] = last
            vol_ccy = _safe_float(it.get("volCcy24h"))
            if vol_ccy is not None and last is not None:
                ind["volume_24h_usd"] = vol_ccy * last
            if last is not None and op24 and op24 > 0:
                ind["price_change_24h_pct"] = (last - op24) / op24 * 100.0

        ofr = _get_json("https://www.okx.com/api/v5/public/funding-rate", {"instId": inst_id})
        ofd = (ofr or {}).get("data", []) if isinstance(ofr, dict) else []
        if ofd:
            ind["funding_rate"] = _safe_float(ofd[0].get("fundingRate"))

        omp = _get_json("https://www.okx.com/api/v5/public/mark-price", {"instType": "SWAP", "instId": inst_id})
        omd = (omp or {}).get("data", []) if isinstance(omp, dict) else []
        if omd:
            ind["mark_price"] = _safe_float(omd[0].get("markPx"))

        oit = _get_json("https://www.okx.com/api/v5/market/index-tickers", {"instId": f"{base}-USDT"})
        oid = (oit or {}).get("data", []) if isinstance(oit, dict) else []
        if oid:
            ind["index_price"] = _safe_float(oid[0].get("idxPx"))

        ooi = _get_json("https://www.okx.com/api/v5/public/open-interest", {"instType": "SWAP", "instId": inst_id})
        ooid = (ooi or {}).get("data", []) if isinstance(ooi, dict) else []
        if ooid:
            oi_ccy = _safe_float(ooid[0].get("oiCcy"))
            ind["open_interest"] = oi_ccy
            if oi_ccy is not None and ind["last_price"] is not None:
                ind["open_interest_usd"] = oi_ccy * ind["last_price"]

        obk = _get_json("https://www.okx.com/api/v5/market/books", {"instId": inst_id, "sz": "20"})
        obd = (obk or {}).get("data", []) if isinstance(obk, dict) else []
        if obd:
            bids = [(float(x[0]), float(x[1])) for x in obd[0].get("bids", [])[:20] if len(x) >= 2]
            asks = [(float(x[0]), float(x[1])) for x in obd[0].get("asks", [])[:20] if len(x) >= 2]
            if bids and asks:
                ob_row["source"] = "okx_swap"
                ob_row.update(_analyze_orderbook(bids, asks))

        ols = _get_json(
            "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio",
            {"ccy": base, "period": "1H"},
        )
        old = (ols or {}).get("data", []) if isinstance(ols, dict) else []
        if old and len(old[0]) >= 2:
            ind["long_short_ratio"] = _safe_float(old[0][1])

    # Derived standardized indicators
    if ind["mark_price"] is not None and ind["index_price"] and ind["index_price"] > 0:
        ind["basis_pct"] = (ind["mark_price"] - ind["index_price"]) / ind["index_price"] * 100.0
    if ind["funding_rate"] is not None:
        ind["funding_annual_pct"] = ind["funding_rate"] * 3.0 * 365.0 * 100.0

    ind["ob_spread_bps"] = ob_row["spread_bps"]
    ind["ob_imb_top5"] = ob_row["imb_top5"]
    ind["ob_imb_top20"] = ob_row["imb_top20"]
    ind["ob_wall_ratio"] = ob_row["wall_ratio"]
    ind["ob_microprice_skew_bps"] = ob_row["microprice_skew_bps"]

    return ind, ob_row


def fetch_global_macro_indicators() -> Dict[str, Any]:
    g: Dict[str, Any] = {
        "fng_value": None,
        "fng_class": "unknown",
        "btc_dominance_pct": None,
        "eth_dominance_pct": None,
        "total_mcap_24h_pct": None,
        "btc_mempool_fee_sat": None,
    }

    fg = _get_json("https://api.alternative.me/fng/?limit=1&format=json")
    fd = (fg or {}).get("data", []) if isinstance(fg, dict) else []
    if fd:
        g["fng_value"] = _safe_float(fd[0].get("value"))
        g["fng_class"] = str(fd[0].get("value_classification", "unknown"))

    cg = _get_json("https://api.coingecko.com/api/v3/global")
    cgd = (cg or {}).get("data", {}) if isinstance(cg, dict) else {}
    if cgd:
        pcts = cgd.get("market_cap_percentage", {}) or {}
        g["btc_dominance_pct"] = _safe_float(pcts.get("btc"))
        g["eth_dominance_pct"] = _safe_float(pcts.get("eth"))
        g["total_mcap_24h_pct"] = _safe_float(cgd.get("market_cap_change_percentage_24h_usd"))

    mp = _get_json("https://mempool.space/api/v1/fees/recommended")
    if isinstance(mp, dict):
        g["btc_mempool_fee_sat"] = _safe_float(mp.get("fastestFee"))

    return g


def _compute_composite_score(row: Dict[str, Any]) -> float:
    """Informational radar gauge [-100, +100] combining contrarian + flow + news."""
    parts: List[float] = []
    # Contrarian funding (high positive funding -> bearish score)
    fr = _safe_float(row.get("funding_rate"))
    if fr is not None:
        parts.append(max(-1.0, min(1.0, -fr / 0.0005)))
    # Orderbook top-20 imbalance
    imb = _safe_float(row.get("ob_imb_top20"))
    if imb is not None:
        parts.append(max(-1.0, min(1.0, imb * 1.8)))
    # Taker flow delta
    tbr = _safe_float(row.get("taker_buy_ratio"))
    if tbr is not None:
        parts.append(max(-1.0, min(1.0, (tbr - 0.5) * 4.0)))
    # Contrarian L/S ratio
    lsr = _safe_float(row.get("long_short_ratio"))
    if lsr is not None and lsr > 0:
        parts.append(max(-1.0, min(1.0, -(math.log(lsr)) * 1.5)))
    # Contrarian Fear & Greed
    fng = _safe_float(row.get("fng_value"))
    if fng is not None:
        parts.append(max(-1.0, min(1.0, -(fng - 50.0) / 35.0)))
    # News sentiment
    ns = _safe_float(row.get("news_sentiment"))
    if ns is not None:
        parts.append(max(-1.0, min(1.0, ns)))

    if not parts:
        return 0.0
    return round(100.0 * float(np.mean(parts)), 1)


def _send_telegram(token: str, chat_id: str, text: str) -> bool:
    if not token or not chat_id:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:3900], "disable_web_page_preview": True},
            timeout=10,
        )
        return r.status_code == 200
    except Exception:
        return False


def _should_alert(ind_rows: List[Dict[str, Any]], news_pkt: Dict[str, Any], g: Dict[str, Any]) -> bool:
    if news_pkt.get("macro_shock"):
        return True
    fng = g.get("fng_value")
    if fng is not None and (fng <= 20 or fng >= 80):
        return True
    for row in ind_rows:
        if row.get("news_shock"):
            return True
        fr = _safe_float(row.get("funding_rate"))
        if fr is not None and abs(fr) >= 0.0005:
            return True
        imb = _safe_float(row.get("ob_imb_top20"))
        if imb is not None and abs(imb) >= 0.45:
            return True
    return False


def _round_row(row: Dict[str, Any], cols: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for c in cols:
        v = row.get(c)
        if isinstance(v, float):
            if c == "funding_rate":
                out[c] = round(v, 6)
            elif "price" in c or c in ("best_bid", "best_ask", "wall_bid_px", "wall_ask_px"):
                out[c] = round(v, 4)
            elif "usd" in c or c == "open_interest":
                out[c] = round(v, 2)
            else:
                out[c] = round(v, 4)
        else:
            out[c] = v
    return out


def _write_markdown_report(
    path: str,
    ts_str: str,
    ind_rows: List[Dict[str, Any]],
    ob_rows: List[Dict[str, Any]],
    news_pkt: Dict[str, Any],
    g: Dict[str, Any],
) -> None:
    lines = [
        f"# گزارش لحظه‌ای رادار بازار ({ts_str})",
        "",
        "## ۱. شاخص‌های کلان و آنچین",
        f"- **ترس و طمع (Fear & Greed):** `{g['fng_value']}` ({g['fng_class']})",
        f"- **دامیننس BTC / ETH:** `{_r(g['btc_dominance_pct'], 2)}%` / `{_r(g['eth_dominance_pct'], 2)}%` | **تغییر مارکت‌کپ ۲۴ساعت:** `{_r(g['total_mcap_24h_pct'], 2)}%`",
        f"- **کارمزد سریع ممپول BTC:** `{g['btc_mempool_fee_sat']} sat/vB`",
        f"- **فیدهای اخبار فعال:** `{len(news_pkt['feeds_ok'])}/{len(NEWS_FEEDS)}` ({', '.join(news_pkt['feeds_ok']) or 'none'}) | **خبرهای جدید ذخیره‌شده:** `{news_pkt['new_articles_added']}` | **کل آرشیو:** `{news_pkt['total_archive_rows']}`",
        f"- **احساسات کلان اخبار:** `{news_pkt['macro_sentiment']:+.3f}` | **پرچم شوک:** `{'⚠️ YES' if news_pkt['macro_shock'] else 'NO'}`",
        "",
        "## ۲. ماتریس شاخص‌های زنده مشتقات و جریان سفارش",
        "",
        "| ارز | منبع | قیمت ($) | ۲۴h% | فاندینگ % | بیسیس % | OI Δ24h% | L/S | Taker Buy | OB Imb20 | اسپرد bps | اخبار | امتیاز رادار |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ind_rows:
        fr_pct = f"{r['funding_rate']*100:+.4f}%" if r["funding_rate"] is not None else "n/a"
        lines.append(
            f"| `{r['symbol']}` | {r['source']} | {r['last_price']} | {r['price_change_24h_pct']} | "
            f"{fr_pct} | {r['basis_pct']} | {r['oi_change_24h_pct']} | {r['long_short_ratio']} | "
            f"{r['taker_buy_ratio']} | {r['ob_imb_top20']} | {r['ob_spread_bps']} | {r['news_sentiment']:+.3f} | **{r['composite_radar_score']:+.1f}** |"
        )

    lines += [
        "",
        "## ۳. خلاصه دیوارهای اردر بوک (Top 20)",
        "",
        "| ارز | Bid Top20 ($) | Ask Top20 ($) | Imb Top5 | Imb Top20 | Micro Skew bps | Wall Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ob in ob_rows:
        lines.append(
            f"| `{ob['symbol']}` | {ob['bid_usd_top20']} | {ob['ask_usd_top20']} | "
            f"{ob['imb_top5']} | {ob['imb_top20']} | {ob['microprice_skew_bps']} | {ob['wall_ratio']} |"
        )

    lines += ["", "## ۴. تیترهای مهم اخیر (۴۸ ساعت گذشته)"]
    if news_pkt["recent_headlines"]:
        for h in news_pkt["recent_headlines"][:8]:
            flg = "⚠️" if h["shock"] else ("🟢" if h["sentiment"] > 0 else "🔴")
            lines.append(f"- {flg} [{h['symbol']} | {h['sentiment']:+.2f} | {h['age_h']}h | {h['source']}] {h['title']}")
    else:
        lines.append("- تیتر اثرگذار تازه‌ای ثبت نشده است.")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    cfg = BotConfig()
    os.makedirs(cfg.cache_dir, exist_ok=True)
    os.makedirs(cfg.report_dir, exist_ok=True)

    now_utc = datetime.now(timezone.utc).replace(microsecond=0)
    ts_str = now_utc.strftime("%Y-%m-%d %H:%M:%S+00:00")
    max_hist = int(os.getenv("MAX_HISTORY_ROWS", "20000"))
    max_news = int(os.getenv("MAX_NEWS_ROWS", "30000"))

    ob_csv = os.path.join(cfg.cache_dir, "orderbook_history.csv")
    ind_csv = os.path.join(cfg.cache_dir, "live_indicators_history.csv")
    latest_json = os.path.join(cfg.report_dir, "live_radar_latest.json")
    latest_md = os.path.join(cfg.report_dir, "live_radar_report.md")

    print(f"[RADAR] Collecting live news, orderbook & indicators at {ts_str}...")
    news_pkt = collect_and_persist_news(cfg.symbols, cfg.news_csv_path, now_utc, max_news_rows=max_news)
    glob = fetch_global_macro_indicators()

    ind_rows: List[Dict[str, Any]] = []
    ob_rows: List[Dict[str, Any]] = []
    for sym in cfg.symbols:
        ind, ob = fetch_symbol_live_data(sym, ts_str)
        ind["fng_value"] = glob["fng_value"]
        ind["btc_dominance_pct"] = glob["btc_dominance_pct"]
        ind["eth_dominance_pct"] = glob["eth_dominance_pct"]
        ind["total_mcap_24h_pct"] = glob["total_mcap_24h_pct"]
        ind["btc_mempool_fee_sat"] = glob["btc_mempool_fee_sat"]
        ind["news_sentiment"] = news_pkt["per_symbol"][sym]["sentiment"]
        ind["news_macro_sentiment"] = news_pkt["macro_sentiment"]
        ind["news_shock"] = int(news_pkt["per_symbol"][sym]["shock"])
        ind["composite_radar_score"] = _compute_composite_score(ind)
        ind_rows.append(_round_row(ind, INDICATORS_COLS))
        ob_rows.append(_round_row(ob, ORDERBOOK_COLS))
        print(
            f"[RADAR] {sym}: px={ind_rows[-1]['last_price']} | src={ind_rows[-1]['source']} | "
            f"FR={ind_rows[-1]['funding_rate']} | OB20={ind_rows[-1]['ob_imb_top20']} | "
            f"News={ind_rows[-1]['news_sentiment']:+.3f} | Score={ind_rows[-1]['composite_radar_score']:+.1f}"
        )

    _append_and_cap_csv(ob_csv, ORDERBOOK_COLS, ob_rows, max_rows=max_hist)
    _append_and_cap_csv(ind_csv, INDICATORS_COLS, ind_rows, max_rows=max_hist)

    packet = {
        "generated_at_utc": ts_str,
        "global": glob,
        "news": news_pkt,
        "indicators": ind_rows,
        "orderbooks": ob_rows,
    }
    with open(latest_json, "w", encoding="utf-8") as f:
        json.dump(packet, f, indent=2, ensure_ascii=False)
    _write_markdown_report(latest_md, ts_str, ind_rows, ob_rows, news_pkt, glob)

    notify_always = os.getenv("NOTIFY_ALWAYS", "false").strip().lower() in ("1", "true", "yes", "on")
    if cfg.telegram_bot_token and cfg.telegram_chat_id and (notify_always or _should_alert(ind_rows, news_pkt, glob)):
        msg_lines = [f"Live Radar ({ts_str})", f"F&G: {glob['fng_value']} ({glob['fng_class']}) | MacroNews: {news_pkt['macro_sentiment']:+.2f}"]
        for r in ind_rows:
            fr_s = f"{r['funding_rate']*100:+.4f}%" if r["funding_rate"] is not None else "n/a"
            msg_lines.append(f"{r['symbol']}: ${r['last_price']} | FR {fr_s} | OB20 {r['ob_imb_top20']} | Score {r['composite_radar_score']:+.1f}")
        if news_pkt["macro_shock"]:
            msg_lines.append("ALERT: Macro news shock detected!")
        sent_ok = _send_telegram(cfg.telegram_bot_token, cfg.telegram_chat_id, "\n".join(msg_lines))
        print(f"[RADAR] Telegram alert sent={sent_ok}")

    print(
        f"[DONE] Radar saved | +{news_pkt['new_articles_added']} news (total {news_pkt['total_archive_rows']}) | "
        f"feeds={len(news_pkt['feeds_ok'])}/{len(NEWS_FEEDS)}"
    )


if __name__ == "__main__":
    main()
