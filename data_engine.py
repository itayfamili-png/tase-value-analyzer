"""מנוע שליפת נתונים מ-yfinance, נרמול אגורות/מטבעות, מיפוי מניות ת"א וזיהוי סקטור."""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

DEFAULT_USD_ILS_FALLBACK = 3.65
MAPPING_PATH = Path(__file__).resolve().parent / "tase_mapping.json"

CURRENCY_SYMBOLS: Dict[str, str] = {
    "ILS": "₪",
    "ILA": "אג'",
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "GBX": "p",
}

UNSUITABLE_SECTOR_KEYWORDS = (
    "financial services",
    "financial",
    "bank",
    "banks",
    "insurance",
    "reit",
    "real estate",
    "capital markets",
    "asset management",
    "credit services",
    "בנק",
    "בנקים",
    "ביטוח",
    "פיננס",
    "נדל\"ן",
    "נדלן",
)

HEADER_ALIASES: Dict[str, List[str]] = {
    "security_id": [
        "security_id",
        "security id",
        "מספר נייר",
        "מס' נייר",
        "מספר נייר ערך",
        "מס׳ נייר",
        "id",
        "isin_local",
        "no",
    ],
    "hebrew_name": [
        "hebrew_name",
        "hebrew name",
        "שם נייר",
        "שם חברה",
        "שם מנפיק",
        "שם",
        "company_he",
    ],
    "english_name": [
        "english_name",
        "english name",
        "company",
        "name",
        "שם באנגלית",
    ],
    "tase_ticker": [
        "tase_ticker",
        "tase ticker",
        "ticker",
        "symbol",
        "סימול",
        "טיקר",
        "סימול ת\"א",
        "סימול בארץ",
    ],
    "us_ticker": [
        "us_ticker",
        "us ticker",
        "dual_ticker",
        "dual ticker",
        "סימול ארה\"ב",
        "סימול דואלי",
        "טיקר ארה\"ב",
    ],
    "sector": [
        "sector",
        "סקטור",
        "ענף",
        "ענף ראשי",
        "industry",
    ],
    "index": [
        "index",
        "מדד",
        "מדדים",
    ],
}


# ---------------------------------------------------------------------------
# עזרי מספרים ומטבעות
# ---------------------------------------------------------------------------

def is_valid_number(value: Any) -> bool:
    """בודק אם ערך הוא מספרי סופי ותקין (לא None / NaN / inf)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        f = float(value)
        return math.isfinite(f)
    except (TypeError, ValueError):
        return False


def safe_float(value: Any) -> Optional[float]:
    """המרה בטוחה ל-float או None."""
    if not is_valid_number(value):
        return None
    return float(value)


def get_currency_symbol(ccy: Optional[str]) -> str:
    if not ccy:
        return ""
    code = str(ccy).strip().upper()
    return CURRENCY_SYMBOLS.get(code, code)


def format_money(
    value: Any,
    currency: Optional[str],
    compact: bool = False,
    decimals: int = 2,
) -> str:
    """מפרמט סכום כספי עם תווית מטבע מפורשת (₪, אג', $)."""
    num = safe_float(value)
    if num is None:
        return "N/A"

    ccy_code = (currency or "").strip().upper()
    sym = get_currency_symbol(ccy_code)
    sign = "-" if num < 0 else ""
    abs_val = abs(num)

    if compact:
        if abs_val >= 1e9:
            num_str = f"{abs_val / 1e9:,.2f}B"
        elif abs_val >= 1e6:
            num_str = f"{abs_val / 1e6:,.2f}M"
        elif abs_val >= 1e3:
            num_str = f"{abs_val / 1e3:,.1f}K"
        else:
            num_str = f"{abs_val:,.{decimals}f}"
    else:
        num_str = f"{abs_val:,.{decimals}f}"

    if ccy_code == "ILA":
        return f"{sign}{num_str} {sym}"
    if sym in ("$", "€", "£", "₪"):
        return f"{sign}{sym}{num_str}"
    return f"{sign}{num_str} {sym}".strip()


def format_pct(value: Any, decimals: int = 1, signed: bool = False) -> str:
    """מפרמט אחוז מיחס עשרוני (למשל 0.15 -> 15.0%)."""
    num = safe_float(value)
    if num is None:
        return "N/A"
    pct = num * 100.0
    prefix = "+" if signed and pct > 0 else ""
    return f"{prefix}{pct:,.{decimals}f}%"


def format_ratio(value: Any, decimals: int = 2, suffix: str = "x") -> str:
    num = safe_float(value)
    if num is None:
        return "N/A"
    return f"{num:,.{decimals}f}{suffix}"


def convert_currency(
    value: Optional[float],
    from_ccy: str,
    to_ccy: str,
    usd_ils_rate: float,
) -> Optional[float]:
    """ממיר בין USD, ILS ו-ILA."""
    v = safe_float(value)
    if v is None:
        return None
    f_ccy = (from_ccy or "").upper()
    t_ccy = (to_ccy or "").upper()
    if not f_ccy or not t_ccy or f_ccy == t_ccy:
        return v

    # נרמול אגורות לשקלים לפני המרה
    if f_ccy == "ILA":
        v /= 100.0
        f_ccy = "ILS"
    if t_ccy == "ILA":
        res = convert_currency(v, f_ccy, "ILS", usd_ils_rate)
        return res * 100.0 if res is not None else None

    if f_ccy == t_ccy:
        return v
    rate = usd_ils_rate if is_valid_number(usd_ils_rate) and usd_ils_rate > 0 else DEFAULT_USD_ILS_FALLBACK
    if f_ccy == "USD" and t_ccy == "ILS":
        return v * rate
    if f_ccy == "ILS" and t_ccy == "USD":
        return v / rate
    return v


# ---------------------------------------------------------------------------
# קישורים חיצוניים (TASE & Maya)
# ---------------------------------------------------------------------------

def get_tase_security_url(security_id: Optional[str]) -> Optional[str]:
    if not security_id:
        return None
    sid = re.sub(r"\D", "", str(security_id))
    if not sid:
        return None
    return f"https://market.tase.co.il/he/market_data/security/{sid}/major_data"


def get_maya_url() -> str:
    return "https://maya.tase.co.il/"


# ---------------------------------------------------------------------------
# מיפוי מניות ת"א והעלאת CSV / Excel
# ---------------------------------------------------------------------------

def load_tase_mapping(path: Path = MAPPING_PATH) -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def _normalize_col_name(col: Any) -> str:
    return str(col or "").strip().lower().replace("_", " ").replace("-", " ")


def _match_header_field(col_name: str) -> Optional[str]:
    norm = _normalize_col_name(col_name)
    for field, aliases in HEADER_ALIASES.items():
        if norm in [_normalize_col_name(a) for a in aliases]:
            return field
    for field, aliases in HEADER_ALIASES.items():
        for alias in aliases:
            a_norm = _normalize_col_name(alias)
            if len(a_norm) >= 3 and a_norm in norm:
                return field
    return None


def _read_xlsx_stdlib(file_bytes: bytes) -> pd.DataFrame:
    """מפענח XLSX קל-משקל ללא תלות חיצונית (zipfile + ElementTree)."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", ns):
                texts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(texts))

        sheet_files = sorted(
            n for n in zf.namelist()
            if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_files:
            raise ValueError("לא נמצא גיליון נתונים בקובץ ה-Excel.")

        sheet_root = ET.fromstring(zf.read(sheet_files[0]))
        rows: List[Dict[int, str]] = []
        max_col = 0

        def _col_index(cell_ref: str) -> int:
            letters = re.match(r"([A-Za-z]+)", cell_ref or "")
            if not letters:
                return 0
            idx = 0
            for ch in letters.group(1).upper():
                idx = idx * 26 + (ord(ch) - ord("A") + 1)
            return idx - 1

        for row_el in sheet_root.findall(".//main:sheetData/main:row", ns):
            row_vals: Dict[int, str] = {}
            for c_el in row_el.findall("main:c", ns):
                ref = c_el.attrib.get("r", "")
                c_idx = _col_index(ref)
                c_type = c_el.attrib.get("t", "")
                val = ""
                if c_type == "s":
                    v_el = c_el.find("main:v", ns)
                    if v_el is not None and v_el.text is not None:
                        s_idx = int(v_el.text)
                        if 0 <= s_idx < len(shared_strings):
                            val = shared_strings[s_idx]
                elif c_type == "inlineStr":
                    t_el = c_el.find(".//main:t", ns)
                    if t_el is not None and t_el.text is not None:
                        val = t_el.text
                else:
                    v_el = c_el.find("main:v", ns)
                    if v_el is not None and v_el.text is not None:
                        val = v_el.text
                row_vals[c_idx] = str(val).strip()
                max_col = max(max_col, c_idx)
            if any(row_vals.values()):
                rows.append(row_vals)

        if not rows:
            return pd.DataFrame()

        table = [[r.get(i, "") for i in range(max_col + 1)] for r in rows]
        headers = [str(h).strip() or f"col_{i}" for i, h in enumerate(table[0])]
        data_rows = table[1:]
        return pd.DataFrame(data_rows, columns=headers)


def parse_uploaded_mapping_file(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """קורא קובץ CSV או Excel מאתר הבורסה וממיר לרשימת רשומות מיפוי."""
    fname = (filename or "").lower()
    df: Optional[pd.DataFrame] = None

    if fname.endswith(".csv"):
        last_err: Optional[Exception] = None
        for enc in ("utf-8-sig", "utf-8", "cp1255", "latin-1"):
            try:
                text = file_bytes.decode(enc)
                df = pd.read_csv(io.StringIO(text), dtype=str)
                break
            except Exception as e:
                last_err = e
        if df is None:
            raise ValueError(f"לא ניתן לפענח את קובץ ה-CSV: {last_err}")
    elif fname.endswith(".xlsx") or fname.endswith(".xls"):
        try:
            df = pd.read_excel(io.BytesIO(file_bytes), dtype=str)
        except Exception:
            if fname.endswith(".xlsx"):
                df = _read_xlsx_stdlib(file_bytes)
            else:
                raise ValueError("פורמט .xls ישן אינו נתמך ללא openpyxl. אנא שמור כ-.xlsx או .csv.")
    else:
        raise ValueError("סוג קובץ לא נתמך. יש להעלות קובץ CSV או XLSX.")

    if df is None or df.empty:
        return []

    df = df.fillna("")
    col_map: Dict[str, str] = {}
    for col in df.columns:
        matched = _match_header_field(str(col))
        if matched and matched not in col_map:
            col_map[matched] = str(col)

    if not any(k in col_map for k in ("tase_ticker", "security_id", "hebrew_name")):
        raise ValueError(
            "לא זוהו עמודות מתאימות בקובץ. ודא שקיימות עמודות כמו security_id / מספר נייר, hebrew_name / שם נייר, tase_ticker / סימול."
        )

    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        sid = str(row.get(col_map.get("security_id", ""), "")).strip()
        if sid.endswith(".0"):
            sid = sid[:-2]
        he_name = str(row.get(col_map.get("hebrew_name", ""), "")).strip()
        en_name = str(row.get(col_map.get("english_name", ""), "")).strip()
        tase_tk = str(row.get(col_map.get("tase_ticker", ""), "")).strip().upper()
        us_tk = str(row.get(col_map.get("us_ticker", ""), "")).strip().upper() or None
        sector = str(row.get(col_map.get("sector", ""), "")).strip() or "לא צוין"
        index_name = str(row.get(col_map.get("index", ""), "")).strip() or "ת\"א (מיובא)"

        if tase_tk and not tase_tk.endswith(".TA"):
            tase_tk = f"{tase_tk}.TA"
        if not tase_tk and not sid and not he_name:
            continue

        records.append({
            "security_id": sid or None,
            "hebrew_name": he_name or en_name or tase_tk or sid,
            "english_name": en_name or (us_tk or tase_tk.replace(".TA", "")),
            "tase_ticker": tase_tk or None,
            "us_ticker": us_tk,
            "sector": sector,
            "index": index_name,
        })

    return records


def merge_tase_mappings(
    base: List[Dict[str, Any]],
    updates: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int, int]:
    """ממזג רשומות מיפוי מעודכנות לתוך המיפוי הקיים."""
    merged = [dict(x) for x in base]
    by_sid = {str(x.get("security_id")).lstrip("0"): i for i, x in enumerate(merged) if x.get("security_id")}
    by_tase = {str(x.get("tase_ticker")).upper(): i for i, x in enumerate(merged) if x.get("tase_ticker")}
    by_us = {str(x.get("us_ticker")).upper(): i for i, x in enumerate(merged) if x.get("us_ticker")}

    added = 0
    updated = 0
    for item in updates:
        sid = str(item.get("security_id") or "").lstrip("0")
        tase_tk = str(item.get("tase_ticker") or "").upper()
        us_tk = str(item.get("us_ticker") or "").upper()

        idx: Optional[int] = None
        if sid and sid in by_sid:
            idx = by_sid[sid]
        elif tase_tk and tase_tk in by_tase:
            idx = by_tase[tase_tk]
        elif us_tk and us_tk in by_us:
            idx = by_us[us_tk]

        if idx is not None:
            for k, v in item.items():
                if v not in (None, "", "לא צוין"):
                    merged[idx][k] = v
            updated += 1
        else:
            new_idx = len(merged)
            merged.append(dict(item))
            if sid:
                by_sid[sid] = new_idx
            if tase_tk:
                by_tase[tase_tk] = new_idx
            if us_tk:
                by_us[us_tk] = new_idx
            added += 1

    return merged, added, updated


def resolve_stock_query(query: str, mapping: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """מאתר מניה לפי: (1) מספר נייר ערך, (2) שם עברי/אנגלי, (3) סימול ת"א, (4) סימול ארה"ב."""
    q = (query or "").strip()
    if not q:
        return None

    q_upper = q.upper()
    q_no_ta = q_upper[:-3] if q_upper.endswith(".TA") else q_upper
    q_digits = q.lstrip("0") if q.isdigit() else ""

    # 1. התאמה מדויקת לפי security_id
    if q.isdigit():
        for entry in mapping:
            sid = str(entry.get("security_id") or "").strip()
            if sid and (sid == q or sid.lstrip("0") == q_digits):
                return dict(entry)
        return None

    # 2. התאמה מדויקת לפי סימול ת"א או ארה"ב
    for entry in mapping:
        tase_tk = str(entry.get("tase_ticker") or "").upper()
        tase_base = tase_tk[:-3] if tase_tk.endswith(".TA") else tase_tk
        us_tk = str(entry.get("us_ticker") or "").upper()
        if q_upper == tase_tk or q_no_ta == tase_base or (us_tk and q_upper == us_tk):
            return dict(entry)

    # 3. התאמה מדויקת לפי שם בעברית / אנגלית
    q_lower = q.lower()
    for entry in mapping:
        he_name = str(entry.get("hebrew_name") or "").strip().lower()
        en_name = str(entry.get("english_name") or "").strip().lower()
        if q_lower == he_name or q_lower == en_name:
            return dict(entry)

    # 4. התאמה חלקית לפי שם בעברית / אנגלית
    for entry in mapping:
        he_name = str(entry.get("hebrew_name") or "").strip().lower()
        en_name = str(entry.get("english_name") or "").strip().lower()
        if q_lower in he_name or q_lower in en_name:
            return dict(entry)

    # 5. הזנה ידנית של סימול שלא מופיע במיפוי
    if re.match(r"^[A-Za-z0-9.\-^]+$", q):
        if q_upper.endswith(".TA"):
            return {
                "security_id": None,
                "hebrew_name": q_no_ta,
                "english_name": q_no_ta,
                "tase_ticker": q_upper,
                "us_ticker": None,
                "sector": "",
                "index": "חיפוש ידני",
            }
        return {
            "security_id": None,
            "hebrew_name": q_upper,
            "english_name": q_upper,
            "tase_ticker": None,
            "us_ticker": q_upper,
            "sector": "",
            "index": "חיפוש ידני",
        }

    return None


# ---------------------------------------------------------------------------
# שליפת שער USD/ILS ונתוני מניה מ-yfinance
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_usd_ils_rate() -> Dict[str, Any]:
    """שולף שער USD/ILS עדכני מ-yfinance עם fallback בטוח."""
    try:
        fx = yf.Ticker("USDILS=X")
        hist = fx.history(period="5d")
        if hist is not None and not hist.empty and "Close" in hist.columns:
            closes = hist["Close"].dropna()
            if not closes.empty:
                rate = float(closes.iloc[-1])
                if 2.0 < rate < 8.0:
                    return {"rate": rate, "is_fallback": False, "source": "USDILS=X (yfinance)"}
        fi = getattr(fx, "fast_info", None)
        if fi:
            lp = safe_float(fi.get("lastPrice") or fi.get("previousClose"))
            if lp and 2.0 < lp < 8.0:
                return {"rate": lp, "is_fallback": False, "source": "USDILS=X (fast_info)"}
    except Exception:
        pass
    return {"rate": DEFAULT_USD_ILS_FALLBACK, "is_fallback": True, "source": "fallback"}


def _sort_statement_columns(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    cols = list(df.columns)
    try:
        cols_sorted = sorted(cols, key=lambda c: pd.to_datetime(c))
    except Exception:
        cols_sorted = cols
    return df[cols_sorted]


def _find_row_series(df: Optional[pd.DataFrame], candidates: List[str]) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    index_map = {str(idx).strip().lower(): idx for idx in df.index}
    for key in candidates:
        low = key.strip().lower()
        if low in index_map:
            return df.loc[index_map[low]]
    # חיפוש חלקי זהיר
    for key in candidates:
        low = key.strip().lower()
        for idx_low, orig_idx in index_map.items():
            if low == idx_low:
                return df.loc[orig_idx]
    return None


def _col_to_year_label(col: Any) -> str:
    try:
        dt = pd.to_datetime(col)
        return str(dt.year)
    except Exception:
        return str(col)[:10]


def _extract_annual_series(df: Optional[pd.DataFrame], candidates: List[str], max_years: int = 5) -> Dict[str, float]:
    """מחלץ סדרה שנתית מסודרת מהישן לחדש (עד max_years שנים)."""
    row = _find_row_series(df, candidates)
    if row is None:
        return {}
    out: Dict[str, float] = {}
    for col, val in row.items():
        num = safe_float(val)
        if num is not None:
            out[_col_to_year_label(col)] = num
    if len(out) > max_years:
        keys = list(out.keys())[-max_years:]
        out = {k: out[k] for k in keys}
    return out


def _extract_ttm_flow(
    q_df: Optional[pd.DataFrame],
    a_df: Optional[pd.DataFrame],
    candidates: List[str],
) -> Tuple[Optional[float], str]:
    """מחשב TTM עבור סעיפי רווח והפסד / תזרים מסכום 4 הרבעונים האחרונים (או שנתי אחרון)."""
    q_row = _find_row_series(q_df, candidates)
    if q_row is not None:
        valid_vals = [safe_float(v) for v in q_row.values if safe_float(v) is not None]
        if len(valid_vals) >= 4:
            return float(sum(valid_vals[-4:])), "4 רבעונים (TTM)"
    a_row = _find_row_series(a_df, candidates)
    if a_row is not None:
        valid_vals = [(c, safe_float(v)) for c, v in a_row.items() if safe_float(v) is not None]
        if valid_vals:
            last_col, last_val = valid_vals[-1]
            return float(last_val), f"שנתי אחרון ({_col_to_year_label(last_col)})"
    return None, "חסר"


def _extract_latest_snapshot(
    q_df: Optional[pd.DataFrame],
    a_df: Optional[pd.DataFrame],
    candidates: List[str],
) -> Tuple[Optional[float], str]:
    """מחלץ ערך מאזני עדכני מהרבעון האחרון או מהשנה האחרונה."""
    for source_label, df in (("רבעון אחרון", q_df), ("מאזן שנתי אחרון", a_df)):
        row = _find_row_series(df, candidates)
        if row is not None:
            valid_vals = [(c, safe_float(v)) for c, v in row.items() if safe_float(v) is not None]
            if valid_vals:
                last_col, last_val = valid_vals[-1]
                return float(last_val), f"{source_label} ({_col_to_year_label(last_col)})"
    return None, "חסר"


def detect_unsuitable_sector(sector: str, industry: str, mapping_sector: str = "") -> Tuple[bool, Optional[str]]:
    """מזהה בנקים, ביטוח, שירותים פיננסיים ונדל"ן מניב / REIT."""
    combined = " | ".join([sector or "", industry or "", mapping_sector or ""]).lower()
    if any(kw in combined for kw in UNSUITABLE_SECTOR_KEYWORDS):
        display_sec = sector or mapping_sector or industry or "פיננסים/נדל\"ן"
        return (
            True,
            f"זוהה סקטור '{display_sec}' (בנקים / ביטוח / פיננסים / נדל\"ן מניב). "
            "צ'ק-ליסט הערך הזה מיועד לחברות יצרניות, מסחריות וטכנולוגיה. "
            "מדדים כמו FCF, Quick Ratio, Cash/Debt ו-ROIC אינם מתאימים חשבונאית לסקטור זה ויש לנתחו בכלים ייעודיים (כגון מכפיל הון P/B, תשואה על ההון ROE, יחס הלימות הון או FFO).",
        )
    return False, None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_data(ticker: str, mapping_sector: str = "") -> Dict[str, Any]:
    """שולף ומנרמל נתונים פיננסיים מלאים מ-yfinance עבור טיקר בודד."""
    tk = (ticker or "").strip().upper()
    if not tk:
        raise ValueError("סימול מניה ריק.")

    fx_info = fetch_usd_ils_rate()
    usd_ils_rate = float(fx_info["rate"])

    yf_tk = yf.Ticker(tk)
    try:
        info = yf_tk.info or {}
    except Exception:
        info = {}

    hist_5d = None
    try:
        hist_5d = yf_tk.history(period="5d")
    except Exception:
        hist_5d = None

    inc_a = _sort_statement_columns(getattr(yf_tk, "income_stmt", None))
    inc_q = _sort_statement_columns(getattr(yf_tk, "quarterly_income_stmt", None))
    bs_a = _sort_statement_columns(getattr(yf_tk, "balance_sheet", None))
    bs_q = _sort_statement_columns(getattr(yf_tk, "quarterly_balance_sheet", None))
    cf_a = _sort_statement_columns(getattr(yf_tk, "cashflow", None))
    cf_q = _sort_statement_columns(getattr(yf_tk, "quarterly_cashflow", None))

    # בדיקה שיש לפחות מחיר או דוחות
    raw_price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose"))
    if raw_price is None and hist_5d is not None and not hist_5d.empty and "Close" in hist_5d.columns:
        closes = hist_5d["Close"].dropna()
        if not closes.empty:
            raw_price = safe_float(closes.iloc[-1])

    if raw_price is None and inc_a is None and bs_a is None:
        raise ValueError(f"לא נמצאו נתונים ב-Yahoo Finance עבור הסימול '{tk}'.")

    raw_trading_ccy = str(info.get("currency") or "").strip().upper()
    if not raw_trading_ccy:
        raw_trading_ccy = "ILA" if tk.endswith(".TA") else "USD"

    raw_mcap = safe_float(info.get("marketCap"))
    shares_info = safe_float(info.get("sharesOutstanding"))

    # חילוץ סדרות דוחות כספיים
    revenue_a = _extract_annual_series(inc_a, ["Total Revenue", "Operating Revenue"])
    op_inc_a = _extract_annual_series(inc_a, ["Operating Income", "EBIT", "Total Operating Income As Reported"])
    ebit_a = _extract_annual_series(inc_a, ["EBIT", "Operating Income"])
    pretax_a = _extract_annual_series(inc_a, ["Pretax Income"])
    tax_a = _extract_annual_series(inc_a, ["Tax Provision"])
    interest_a = _extract_annual_series(inc_a, ["Interest Expense", "Interest Expense Non Operating"])
    net_inc_a = _extract_annual_series(inc_a, ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"])
    eps_a = _extract_annual_series(inc_a, ["Diluted EPS", "Basic EPS"])
    shares_a = _extract_annual_series(inc_a, ["Diluted Average Shares", "Basic Average Shares"])
    ebitda_a = _extract_annual_series(inc_a, ["EBITDA", "Normalized EBITDA"])
    da_a = _extract_annual_series(cf_a, ["Depreciation And Amortization", "Depreciation Amortization Depletion"])

    ocf_a = _extract_annual_series(
        cf_a,
        ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Total Cash From Operating Activities"],
    )
    capex_a = _extract_annual_series(cf_a, ["Capital Expenditure", "Purchase Of PPE"])
    fcf_direct_a = _extract_annual_series(cf_a, ["Free Cash Flow"])
    buybacks_a = _extract_annual_series(cf_a, ["Repurchase Of Capital Stock", "Common Stock Payments"])
    dividends_a = _extract_annual_series(cf_a, ["Cash Dividends Paid", "Common Stock Dividend Paid"])

    # חישוב FCF מפורש: OCF - abs(CapEx) עם גיבוי ל-Free Cash Flow של Yahoo
    fcf_a: Dict[str, float] = {}
    all_cf_years = sorted(set(ocf_a.keys()) | set(fcf_direct_a.keys()))
    for y in all_cf_years:
        if y in ocf_a and y in capex_a:
            fcf_a[y] = ocf_a[y] - abs(capex_a[y])
        elif y in fcf_direct_a:
            fcf_a[y] = fcf_direct_a[y]
        elif y in ocf_a:
            fcf_a[y] = ocf_a[y]

    equity_a = _extract_annual_series(
        bs_a,
        ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"],
    )
    total_debt_a = _extract_annual_series(bs_a, ["Total Debt"])
    if not total_debt_a:
        lt_debt = _extract_annual_series(bs_a, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"])
        st_debt = _extract_annual_series(bs_a, ["Current Debt", "Current Debt And Capital Lease Obligation"])
        for y in sorted(set(lt_debt.keys()) | set(st_debt.keys())):
            total_debt_a[y] = lt_debt.get(y, 0.0) + st_debt.get(y, 0.0)

    cash_a = _extract_annual_series(
        bs_a,
        [
            "Cash Cash Equivalents And Short Term Investments",
            "Cash And Cash Equivalents",
            "Cash Financial",
        ],
    )
    curr_assets_a = _extract_annual_series(bs_a, ["Current Assets"])
    inventory_a = _extract_annual_series(bs_a, ["Inventory"])
    curr_liab_a = _extract_annual_series(bs_a, ["Current Liabilities"])

    # TTM & נתונים עדכניים
    revenue_ttm, rev_ttm_src = _extract_ttm_flow(inc_q, inc_a, ["Total Revenue", "Operating Revenue"])
    op_inc_ttm, _ = _extract_ttm_flow(inc_q, inc_a, ["Operating Income", "EBIT"])
    net_inc_ttm, _ = _extract_ttm_flow(inc_q, inc_a, ["Net Income", "Net Income Common Stockholders"])
    interest_ttm, _ = _extract_ttm_flow(inc_q, inc_a, ["Interest Expense", "Interest Expense Non Operating"])
    ebitda_ttm, _ = _extract_ttm_flow(inc_q, inc_a, ["EBITDA", "Normalized EBITDA"])
    da_ttm, _ = _extract_ttm_flow(cf_q, cf_a, ["Depreciation And Amortization", "Depreciation Amortization Depletion"])
    if ebitda_ttm is None and op_inc_ttm is not None:
        ebitda_ttm = op_inc_ttm + (abs(da_ttm) if da_ttm is not None else 0.0)

    ocf_ttm, fcf_ttm_src = _extract_ttm_flow(
        cf_q, cf_a,
        ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Total Cash From Operating Activities"],
    )
    capex_ttm, _ = _extract_ttm_flow(cf_q, cf_a, ["Capital Expenditure", "Purchase Of PPE"])
    fcf_direct_ttm, _ = _extract_ttm_flow(cf_q, cf_a, ["Free Cash Flow"])
    if ocf_ttm is not None and capex_ttm is not None:
        fcf_ttm = ocf_ttm - abs(capex_ttm)
    elif fcf_direct_ttm is not None:
        fcf_ttm = fcf_direct_ttm
    else:
        fcf_ttm = ocf_ttm

    cash_latest, cash_src = _extract_latest_snapshot(
        bs_q, bs_a,
        ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Cash Financial"],
    )
    debt_latest, _ = _extract_latest_snapshot(bs_q, bs_a, ["Total Debt"])
    if debt_latest is None:
        lt_d, _ = _extract_latest_snapshot(bs_q, bs_a, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"])
        st_d, _ = _extract_latest_snapshot(bs_q, bs_a, ["Current Debt", "Current Debt And Capital Lease Obligation"])
        if lt_d is not None or st_d is not None:
            debt_latest = (lt_d or 0.0) + (st_d or 0.0)
    curr_assets_latest, _ = _extract_latest_snapshot(bs_q, bs_a, ["Current Assets"])
    inventory_latest, _ = _extract_latest_snapshot(bs_q, bs_a, ["Inventory"])
    curr_liab_latest, _ = _extract_latest_snapshot(bs_q, bs_a, ["Current Liabilities"])
    equity_latest, _ = _extract_latest_snapshot(
        bs_q, bs_a,
        ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"],
    )

    latest_diluted_shares = shares_info
    if not latest_diluted_shares and shares_a:
        latest_diluted_shares = list(shares_a.values())[-1]

    # EPS TTM: סכום 4 רבעונים (או חישוב מרווח נקי/מניות או שנתי אחרון)
    eps_ttm, eps_ttm_src = _extract_ttm_flow(inc_q, inc_a, ["Diluted EPS", "Basic EPS"])
    if eps_ttm is None and net_inc_ttm is not None and latest_diluted_shares and latest_diluted_shares > 0:
        eps_ttm = net_inc_ttm / latest_diluted_shares
        eps_ttm_src = "מחושב (רווח נקי TTM / מניות)"

    # ------------------------------------------------------------------
    # נרמול אגורות (ILA -> ILS) ומטבעות (Trading CCY -> Financial CCY)
    # ------------------------------------------------------------------
    price_was_agorot = False
    original_trading_ccy = raw_trading_ccy
    trading_ccy_norm = raw_trading_ccy
    price_trading_norm = raw_price
    mcap_trading_norm = raw_mcap

    if raw_trading_ccy == "ILA":
        price_was_agorot = True
        trading_ccy_norm = "ILS"
        if raw_price is not None:
            price_trading_norm = raw_price / 100.0
        # אימות האם marketCap הגיע באגורות או בשקלים
        if raw_mcap is not None and price_trading_norm and latest_diluted_shares and latest_diluted_shares > 0:
            implied_mcap_ils = price_trading_norm * latest_diluted_shares
            if implied_mcap_ils > 0 and (raw_mcap / implied_mcap_ils) > 30.0:
                mcap_trading_norm = raw_mcap / 100.0
            else:
                mcap_trading_norm = raw_mcap
    elif tk.endswith(".TA") and raw_price is not None and raw_mcap is not None and latest_diluted_shares and latest_diluted_shares > 0:
        # בדיקת רשת ביטחון למקרה ש-Yahoo מסמן בטעות ILS במקום ILA
        ratio = raw_price / (raw_mcap / latest_diluted_shares)
        if 50.0 <= ratio <= 150.0:
            price_was_agorot = True
            original_trading_ccy = "ILA"
            trading_ccy_norm = "ILS"
            price_trading_norm = raw_price / 100.0

    # השלמת Market Cap אם חסר
    if mcap_trading_norm is None and price_trading_norm is not None and latest_diluted_shares:
        mcap_trading_norm = price_trading_norm * latest_diluted_shares

    raw_fin_ccy = str(info.get("financialCurrency") or trading_ccy_norm or "ILS").strip().upper()
    financial_ccy = "ILS" if raw_fin_ccy == "ILA" else raw_fin_ccy
    report_ccy = financial_ccy

    conversion_applied = (trading_ccy_norm != report_ccy) or price_was_agorot
    price_report_ccy = convert_currency(price_trading_norm, trading_ccy_norm, report_ccy, usd_ils_rate)
    mcap_report_ccy = convert_currency(mcap_trading_norm, trading_ccy_norm, report_ccy, usd_ils_rate)

    # בדיקת עקביות שווי שוק / מחיר (שומר מפני מצב שבו marketCap מ-Yahoo הגיע ב-USD למניה הנסחרת ב-ILS)
    if (
        price_report_ccy is not None
        and mcap_report_ccy is not None
        and latest_diluted_shares
        and latest_diluted_shares > 0
    ):
        implied_mcap = price_report_ccy * latest_diluted_shares
        if implied_mcap > 0:
            diff_ratio = mcap_report_ccy / implied_mcap
            if diff_ratio < 0.5 or diff_ratio > 2.0:
                mcap_report_ccy = implied_mcap

    # Forward PE & Forward EPS (עם הגנה מבאג פי 100 / מטבע של Yahoo בטיקרים .TA)
    info_fwd_pe = safe_float(info.get("forwardPE"))
    info_fwd_eps = safe_float(info.get("forwardEps"))
    info_trail_pe = safe_float(info.get("trailingPE"))

    trailing_pe_calc: Optional[float] = None
    if price_report_ccy is not None and eps_ttm is not None and eps_ttm > 0:
        trailing_pe_calc = price_report_ccy / eps_ttm
    elif info_trail_pe is not None and info_trail_pe > 0 and info_trail_pe < 500:
        trailing_pe_calc = info_trail_pe

    forward_pe_final: Optional[float] = None
    if info_fwd_eps is not None and info_fwd_eps > 0 and price_report_ccy is not None:
        fwd_pe_from_eps = price_report_ccy / info_fwd_eps
        if info_fwd_pe is not None and info_fwd_pe > 0:
            # אם info_fwd_pe סביר והולם את היחס מול fwd_pe_from_eps נשתמש בו
            if trailing_pe_calc and 0.15 * trailing_pe_calc <= info_fwd_pe <= 6.0 * trailing_pe_calc:
                forward_pe_final = info_fwd_pe
            elif trailing_pe_calc and 0.15 * trailing_pe_calc <= fwd_pe_from_eps <= 6.0 * trailing_pe_calc:
                forward_pe_final = fwd_pe_from_eps
            else:
                forward_pe_final = fwd_pe_from_eps if fwd_pe_from_eps < 250 else (info_fwd_pe if info_fwd_pe < 250 else None)
        else:
            forward_pe_final = fwd_pe_from_eps if fwd_pe_from_eps < 250 else None
    elif info_fwd_pe is not None and 0 < info_fwd_pe < 250:
        forward_pe_final = info_fwd_pe

    # סקטור ואזהרה
    sector = str(info.get("sector") or "").strip()
    industry = str(info.get("industry") or "").strip()
    is_unsuitable, sector_warning = detect_unsuitable_sector(sector, industry, mapping_sector)

    currency_profile = {
        "original_trading_currency": original_trading_ccy,
        "price_was_agorot": price_was_agorot,
        "raw_price": raw_price,
        "trading_currency_normalized": trading_ccy_norm,
        "price_trading_normalized": price_trading_norm,
        "financial_currency": financial_ccy,
        "report_currency": report_ccy,
        "usd_ils_rate": usd_ils_rate,
        "fx_is_fallback": bool(fx_info["is_fallback"]),
        "fx_source": fx_info["source"],
        "price_report_ccy": price_report_ccy,
        "market_cap_report_ccy": mcap_report_ccy,
        "conversion_applied": conversion_applied,
    }

    return {
        "ticker": tk,
        "company_name": info.get("longName") or info.get("shortName") or tk,
        "sector": sector or mapping_sector or "לא ידוע",
        "industry": industry or "לא ידוע",
        "is_unsuitable_sector": is_unsuitable,
        "sector_warning": sector_warning,
        "has_analyst_coverage": forward_pe_final is not None,
        "currency_profile": currency_profile,
        "market": {
            "price_report_ccy": price_report_ccy,
            "market_cap_report_ccy": mcap_report_ccy,
            "shares_outstanding": latest_diluted_shares,
            "trailing_pe": trailing_pe_calc,
            "info_trailing_pe": info_trail_pe,
            "forward_pe": forward_pe_final,
            "forward_eps": info_fwd_eps,
            "dividend_yield": safe_float(info.get("dividendYield")),
            "beta": safe_float(info.get("beta")),
            "fifty_two_week_high": convert_currency(
                (safe_float(info.get("fiftyTwoWeekHigh")) / 100.0) if (price_was_agorot and safe_float(info.get("fiftyTwoWeekHigh")) is not None) else safe_float(info.get("fiftyTwoWeekHigh")),
                trading_ccy_norm, report_ccy, usd_ils_rate,
            ),
            "fifty_two_week_low": convert_currency(
                (safe_float(info.get("fiftyTwoWeekLow")) / 100.0) if (price_was_agorot and safe_float(info.get("fiftyTwoWeekLow")) is not None) else safe_float(info.get("fiftyTwoWeekLow")),
                trading_ccy_norm, report_ccy, usd_ils_rate,
            ),
        },
        "ttm": {
            "revenue": revenue_ttm,
            "revenue_source": rev_ttm_src,
            "operating_income": op_inc_ttm,
            "net_income": net_inc_ttm,
            "interest_expense": interest_ttm,
            "ebitda": ebitda_ttm,
            "eps": eps_ttm,
            "eps_source": eps_ttm_src,
            "ocf": ocf_ttm,
            "capex": capex_ttm,
            "fcf": fcf_ttm,
            "fcf_source": fcf_ttm_src,
        },
        "latest_bs": {
            "cash": cash_latest,
            "cash_source": cash_src,
            "total_debt": debt_latest,
            "current_assets": curr_assets_latest,
            "inventory": inventory_latest if inventory_latest is not None else 0.0,
            "current_liabilities": curr_liab_latest,
            "equity": equity_latest,
        },
        "annual": {
            "revenue": revenue_a,
            "operating_income": op_inc_a,
            "ebit": ebit_a,
            "pretax_income": pretax_a,
            "tax_provision": tax_a,
            "interest_expense": interest_a,
            "net_income": net_inc_a,
            "eps": eps_a,
            "diluted_shares": shares_a,
            "ebitda": ebitda_a,
            "da": da_a,
            "ocf": ocf_a,
            "capex": capex_a,
            "fcf": fcf_a,
            "equity": equity_a,
            "total_debt": total_debt_a,
            "cash": cash_a,
            "current_assets": curr_assets_a,
            "inventory": inventory_a,
            "current_liabilities": curr_liab_a,
            "buybacks": buybacks_a,
            "dividends_paid": dividends_a,
        },
    }
