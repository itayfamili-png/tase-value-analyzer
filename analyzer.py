"""מנוע ניתוח צ'ק-ליסט ערך בשני מצבים (PDF מקורי / מורחב), Diff Engine, DCF, מטריצת רגישות ו-Reverse DCF."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_engine import (
    format_money,
    format_pct,
    format_ratio,
    is_valid_number,
    safe_float,
)


# ---------------------------------------------------------------------------
# עזרים מתמטיים (CAGR ומגמה)
# ---------------------------------------------------------------------------

def calc_cagr(series: Dict[str, float]) -> Optional[float]:
    """מחשב קצב צמיחה שנתי ממוצע (CAGR) מסדרה ממוינת (ישן -> חדש)."""
    clean = [(k, safe_float(v)) for k, v in (series or {}).items() if safe_float(v) is not None]
    if len(clean) < 2:
        return None
    start_val = clean[0][1]
    end_val = clean[-1][1]
    if start_val is None or end_val is None or start_val <= 0 or end_val <= 0:
        return None
    try:
        y_start = int(clean[0][0][:4])
        y_end = int(clean[-1][0][:4])
        n = y_end - y_start
    except Exception:
        n = len(clean) - 1
    if n <= 0:
        return None
    return (end_val / start_val) ** (1.0 / n) - 1.0


def calc_yoy(series: Dict[str, float]) -> Optional[float]:
    clean = [safe_float(v) for v in (series or {}).values() if safe_float(v) is not None]
    if len(clean) < 2:
        return None
    prev, last = clean[-2], clean[-1]
    if prev is None or last is None or prev == 0:
        return None
    return (last - prev) / abs(prev)


def is_upward_trend(series: Dict[str, float]) -> Optional[bool]:
    """בודק מגמת עלייה באמצעות שיפוע לינארי חיובי + סוף גדול מהתחלה."""
    clean = [safe_float(v) for v in (series or {}).values() if safe_float(v) is not None]
    if len(clean) < 2:
        return None
    y = np.array(clean, dtype=float)
    x = np.arange(len(y), dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    return bool(slope > 0 and y[-1] >= y[0])


def _trend_label(upward: Optional[bool]) -> str:
    if upward is True:
        return "↗ במגמת עלייה"
    if upward is False:
        return "↘ מגמה יורדת / שטוחה"
    return "—"


def _latest_val(series: Dict[str, float]) -> Optional[float]:
    clean = [safe_float(v) for v in (series or {}).values() if safe_float(v) is not None]
    return clean[-1] if clean else None


# ---------------------------------------------------------------------------
# חישוב ROIC שנתי
# ---------------------------------------------------------------------------

def compute_roic_series(annual: Dict[str, Dict[str, float]]) -> Tuple[Dict[str, float], bool]:
    """מחשב ROIC = NOPAT / Invested Capital לכל שנה זמינה."""
    ebit_s = annual.get("ebit") or annual.get("operating_income") or {}
    pretax_s = annual.get("pretax_income") or {}
    tax_s = annual.get("tax_provision") or {}
    debt_s = annual.get("total_debt") or {}
    eq_s = annual.get("equity") or {}
    cash_s = annual.get("cash") or {}

    roic_map: Dict[str, float] = {}
    used_fallback_ic = False

    for y in sorted(ebit_s.keys()):
        ebit = safe_float(ebit_s.get(y))
        debt = safe_float(debt_s.get(y)) or 0.0
        eq = safe_float(eq_s.get(y))
        cash = safe_float(cash_s.get(y)) or 0.0

        if ebit is None or eq is None:
            continue

        pretax = safe_float(pretax_s.get(y))
        tax = safe_float(tax_s.get(y))
        if pretax is not None and pretax > 0 and tax is not None:
            eff_tax = max(0.0, min(0.45, tax / pretax))
        else:
            eff_tax = 0.23  # שיעור מס חברות ישראלי סטנדרטי

        nopat = ebit * (1.0 - eff_tax)
        invested_capital = debt + eq - cash
        if invested_capital <= 0:
            invested_capital = debt + eq
            used_fallback_ic = True
        if invested_capital <= 0:
            continue

        roic_map[y] = nopat / invested_capital

    return roic_map, used_fallback_ic


# ---------------------------------------------------------------------------
# מנוע צ'ק-ליסט דו-מצבי + Diff Engine
# ---------------------------------------------------------------------------

def _make_metric(
    key: str,
    name_he: str,
    value_display: str,
    trend_or_detail: str,
    pdf_status: str,
    pdf_note: str,
    ext_status: str,
    ext_note: str,
    diff_reason: str = "",
    force_diff: bool = False,
) -> Dict[str, Any]:
    has_diff = force_diff or (pdf_status != ext_status)
    return {
        "key": key,
        "name_he": name_he,
        "value_display": value_display,
        "trend_or_detail": trend_or_detail,
        "pdf_status": pdf_status,       # pass | fail | warn | na | info
        "pdf_note": pdf_note,
        "ext_status": ext_status,       # pass | fail | warn | na | info
        "ext_note": ext_note,
        "has_diff": has_diff,
        "diff_reason": diff_reason if has_diff else "",
    }


def _summarize_statuses(metrics: List[Dict[str, Any]], status_field: str) -> Dict[str, int]:
    counts = {"pass": 0, "fail": 0, "warn": 0, "na": 0, "info": 0, "scored_total": 0}
    for m in metrics:
        st_code = m.get(status_field, "na")
        if st_code in counts:
            counts[st_code] += 1
        if st_code in ("pass", "fail", "warn"):
            counts["scored_total"] += 1
    return counts


def analyze_stock(stock_data: Dict[str, Any], pdf_cash_debt_threshold: float = 0.6) -> Dict[str, Any]:
    """מריץ את כל המדדים בשני המצבים (original_pdf ו-extended) ומפיק השוואת Diff."""
    ccy = stock_data["currency_profile"]["report_currency"]
    mkt = stock_data["market"]
    ttm = stock_data["ttm"]
    bs = stock_data["latest_bs"]
    ann = stock_data["annual"]

    metrics: List[Dict[str, Any]] = []

    # 1. Trailing PE
    trailing_pe = safe_float(mkt.get("trailing_pe"))
    eps_ttm = safe_float(ttm.get("eps"))
    if trailing_pe is not None and trailing_pe > 0:
        pe_val_str = format_ratio(trailing_pe, 2, "x")
        if trailing_pe <= 20:
            pe_st, pe_note = "pass", "מכפיל רווח סביר (≤ 20x) — יש להשוות לענף"
        elif trailing_pe <= 35:
            pe_st, pe_note = "warn", "מכפיל בינוני-גבוה — מצריך צמיחה חזקה או השוואה לענף"
        else:
            pe_st, pe_note = "warn", "מכפיל רווח גבוה (> 35x) — להשוות להיסטוריה ולענף"
    elif eps_ttm is not None and eps_ttm <= 0:
        pe_val_str = "שלילי"
        pe_st, pe_note = "fail", f"רווח למניה שלילי ({format_money(eps_ttm, ccy)})"
    else:
        pe_val_str = "N/A"
        pe_st, pe_note = "na", "חסרים נתוני רווח למניה לחישוב PE"

    metrics.append(
        _make_metric(
            "trailing_pe",
            "מכפיל רווח נוכחי (Trailing PE)",
            pe_val_str,
            f"EPS TTM: {format_money(eps_ttm, ccy)}",
            pe_st,
            pe_note,
            pe_st,
            pe_note,
        )
    )

    # 2. Forward PE
    forward_pe = safe_float(mkt.get("forward_pe"))
    if forward_pe is not None and forward_pe > 0:
        fpe_val_str = format_ratio(forward_pe, 2, "x")
        if trailing_pe is not None and trailing_pe > 0:
            if forward_pe < trailing_pe:
                fpe_st = "pass"
                fpe_note = f"נמוך מה-PE הנוכחי ({forward_pe:.1f}x < {trailing_pe:.1f}x)"
            else:
                fpe_st = "fail"
                fpe_note = f"גבוה או שווה ל-PE הנוכחי ({forward_pe:.1f}x ≥ {trailing_pe:.1f}x)"
        else:
            fpe_st = "info"
            fpe_note = "תחזית קיימת אך אין PE נוכחי חיובי להשוואה"
        fpe_detail = f"תחזית EPS: {format_money(mkt.get('forward_eps'), ccy)}" if mkt.get("forward_eps") else "כיסוי אנליסטים זמין"
    else:
        fpe_val_str = "אין תחזית אנליסטים"
        fpe_st = "na"
        fpe_note = "אין כיסוי אנליסטים ב-Yahoo Finance למניה זו"
        fpe_detail = "נפוץ במניות ת\"א ללא סיקור בוול סטריט"

    metrics.append(
        _make_metric(
            "forward_pe",
            "מכפיל רווח עתידי (Forward PE)",
            fpe_val_str,
            fpe_detail,
            fpe_st,
            fpe_note,
            fpe_st,
            fpe_note,
        )
    )

    # 3. ROIC
    roic_series, roic_used_fallback_ic = compute_roic_series(ann)
    roic_latest = _latest_val(roic_series)
    roic_up = is_upward_trend(roic_series)
    if roic_latest is not None:
        roic_val_str = format_pct(roic_latest, 1)
        ic_note = " (ללא ניכוי מזומן בגלל עודף מזומן)" if roic_used_fallback_ic else ""
        if roic_latest > 0.15 and (roic_up is True or len(roic_series) < 2):
            roic_st, roic_note = "pass", f"מעל 15% ובמגמת עלייה{ic_note}"
        elif roic_latest > 0.15:
            roic_st, roic_note = "warn", f"מעל 15% אך לא במגמת עלייה עקבית{ic_note}"
        else:
            roic_st, roic_note = "fail", f"מתחת ליעד של 15%{ic_note}"
        roic_detail = f"{_trend_label(roic_up)} | {len(roic_series)} שנים"
    else:
        roic_val_str, roic_st, roic_note, roic_detail = "N/A", "na", "אין די נתונים לחישוב ROIC", "—"

    metrics.append(
        _make_metric(
            "roic",
            "תשואה על ההון המושקע (ROIC)",
            roic_val_str,
            roic_detail,
            roic_st,
            roic_note,
            roic_st,
            roic_note,
        )
    )

    # 4. Sales / Revenue
    rev_s = ann.get("revenue") or {}
    rev_cagr = calc_cagr(rev_s)
    rev_yoy = calc_yoy(rev_s)
    rev_up = is_upward_trend(rev_s)
    rev_ttm = safe_float(ttm.get("revenue"))
    if rev_cagr is not None:
        rev_val_str = f"CAGR {format_pct(rev_cagr, 1, signed=True)}"
        if rev_cagr > 0.10 and rev_up is True:
            rev_st, rev_note = "pass", "צמיחה מעל 10% ובמגמת עלייה"
        elif rev_cagr > 0.10:
            rev_st, rev_note = "warn", "CAGR מעל 10% אך המגמה אינה עולה רציפה"
        else:
            rev_st, rev_note = "fail", f"CAGR מתחת ל-10% ({format_pct(rev_cagr, 1)})"
        rev_detail = f"TTM: {format_money(rev_ttm, ccy, compact=True)} | YoY: {format_pct(rev_yoy, 1, signed=True)} | {_trend_label(rev_up)}"
    else:
        rev_val_str = format_money(rev_ttm, ccy, compact=True) if rev_ttm is not None else "N/A"
        rev_st, rev_note, rev_detail = "na", "אין מספיק שנים לחישוב CAGR", "—"

    metrics.append(
        _make_metric(
            "sales",
            "הכנסות / מכירות (Sales)",
            rev_val_str,
            rev_detail,
            rev_st,
            rev_note,
            rev_st,
            rev_note,
        )
    )

    # 5. EPS
    eps_s = ann.get("eps") or {}
    eps_cagr = calc_cagr(eps_s)
    eps_yoy = calc_yoy(eps_s)
    eps_up = is_upward_trend(eps_s)
    eps_last = _latest_val(eps_s)
    if (eps_ttm is not None and eps_ttm <= 0) or (eps_last is not None and eps_last <= 0):
        eps_val_str = format_money(eps_ttm if eps_ttm is not None else eps_last, ccy)
        eps_st, eps_note = "fail", "EPS שלילי/אפסי — דגל אדום"
        eps_detail = f"שנתי אחרון: {format_money(eps_last, ccy)}"
    elif eps_cagr is not None:
        eps_val_str = f"CAGR {format_pct(eps_cagr, 1, signed=True)}"
        if eps_cagr > 0.10 and eps_up is True:
            eps_st, eps_note = "pass", "צמיחה מעל 10% ובמגמת עלייה"
        elif eps_cagr > 0.10:
            eps_st, eps_note = "warn", "CAGR מעל 10% אך המגמה תנודתית"
        else:
            eps_st, eps_note = "fail", f"CAGR מתחת ל-10% ({format_pct(eps_cagr, 1)})"
        eps_detail = f"TTM: {format_money(eps_ttm, ccy)} | YoY: {format_pct(eps_yoy, 1, signed=True)} | {_trend_label(eps_up)}"
    else:
        eps_val_str = format_money(eps_ttm, ccy) if eps_ttm is not None else "N/A"
        eps_st, eps_note, eps_detail = "na", "אין די שנות רווח חיוביות לחישוב CAGR", f"EPS אחרון: {format_money(eps_last, ccy)}"

    metrics.append(
        _make_metric(
            "eps",
            "רווח למניה (Diluted EPS)",
            eps_val_str,
            eps_detail,
            eps_st,
            eps_note,
            eps_st,
            eps_note,
        )
    )

    # 6. Free Cash Flow
    fcf_s = ann.get("fcf") or {}
    fcf_cagr = calc_cagr(fcf_s)
    fcf_yoy = calc_yoy(fcf_s)
    fcf_up = is_upward_trend(fcf_s)
    fcf_ttm = safe_float(ttm.get("fcf"))
    if fcf_ttm is not None and fcf_ttm <= 0:
        fcf_val_str = format_money(fcf_ttm, ccy, compact=True)
        fcf_st, fcf_note = "fail", "תזרים מזומנים חופשי (TTM) שלילי"
        fcf_detail = f"מקור: {ttm.get('fcf_source', '')}"
    elif fcf_cagr is not None:
        fcf_val_str = f"CAGR {format_pct(fcf_cagr, 1, signed=True)}"
        if fcf_cagr > 0.10 and fcf_up is True:
            fcf_st, fcf_note = "pass", "צמיחה מעל 10% ובמגמת עלייה"
        elif fcf_cagr > 0.10:
            fcf_st, fcf_note = "warn", "CAGR מעל 10% אך המגמה תנודתית"
        else:
            fcf_st, fcf_note = "fail", f"CAGR מתחת ל-10% ({format_pct(fcf_cagr, 1)})"
        fcf_detail = f"TTM: {format_money(fcf_ttm, ccy, compact=True)} | YoY: {format_pct(fcf_yoy, 1, signed=True)} | {_trend_label(fcf_up)}"
    else:
        fcf_val_str = format_money(fcf_ttm, ccy, compact=True) if fcf_ttm is not None else "N/A"
        fcf_st, fcf_note, fcf_detail = "na", "אין די שנות FCF חיוביות לחישוב CAGR", f"TTM: {format_money(fcf_ttm, ccy, compact=True)}"

    metrics.append(
        _make_metric(
            "fcf",
            "תזרים מזומנים חופשי (FCF)",
            fcf_val_str,
            fcf_detail,
            fcf_st,
            fcf_note,
            fcf_st,
            fcf_note,
        )
    )

    # 7. Book Value (הבדל בין מצב PDF למצב מורחב!)
    eq_s = ann.get("equity") or {}
    eq_cagr = calc_cagr(eq_s)
    eq_up = is_upward_trend(eq_s)
    eq_latest = safe_float(bs.get("equity"))
    if eq_latest is None:
        eq_latest = _latest_val(eq_s)

    total_buybacks = sum(abs(v) for v in (ann.get("buybacks") or {}).values() if is_valid_number(v))
    total_dividends = sum(abs(v) for v in (ann.get("dividends_paid") or {}).values() if is_valid_number(v))
    has_meaningful_capital_return = (total_buybacks > 0 or total_dividends > 0) and (
        (eq_latest is not None and eq_latest != 0 and (total_buybacks + total_dividends) >= 0.10 * abs(eq_latest))
        or total_buybacks > 0
    )
    cap_return_str = f"דיבידנדים: {format_money(total_dividends, ccy, compact=True)} | Buybacks: {format_money(total_buybacks, ccy, compact=True)}"

    if eq_latest is not None and eq_latest <= 0:
        bv_val_str = format_money(eq_latest, ccy, compact=True)
        bv_pdf_st, bv_pdf_note = "fail", "הון עצמי שלילי — נכשל במצב PDF מקורי"
        if has_meaningful_capital_return:
            bv_ext_st = "warn"
            bv_ext_note = "הון עצמי שלילי אך קיים החזר הון משמעותי (Buybacks/דיבידנדים) — דגל לבדיקה ידנית ולא פסילה אוטומטית"
            bv_diff = "במצב PDF הון עצמי שלילי נכשל אוטומטית; במצב המורחב מסומן כדגל לבדיקה בגלל החזר הון לבעלי המניות."
        else:
            bv_ext_st, bv_ext_note, bv_diff = "fail", "הון עצמי שלילי ללא החזר הון משמעותי", ""
        bv_detail = cap_return_str
    elif eq_cagr is not None:
        bv_val_str = f"CAGR {format_pct(eq_cagr, 1, signed=True)}"
        if eq_cagr > 0.10 and eq_up is True:
            bv_pdf_st, bv_pdf_note = "pass", "צמיחה מעל 10% ובמגמת עלייה"
            bv_ext_st, bv_ext_note, bv_diff = "pass", "צמיחה מעל 10% ובמגמת עלייה", ""
        elif eq_cagr > 0.10:
            bv_pdf_st, bv_pdf_note = "warn", "CAGR מעל 10% אך לא במגמת עלייה רציפה"
            bv_ext_st, bv_ext_note, bv_diff = "warn", "CAGR מעל 10% אך לא במגמת עלייה רציפה", ""
        else:
            bv_pdf_st = "fail"
            bv_pdf_note = f"צמיחת הון עצמי נמוכה מ-10% ({format_pct(eq_cagr, 1)})"
            if has_meaningful_capital_return and (eq_cagr < 0.05 or eq_up is False):
                bv_ext_st = "warn"
                bv_ext_note = "הון עצמי איטי/יורד אך יש חלוקת דיבידנד או רכישה עצמית משמעותית — דגל לבדיקה"
                bv_diff = "במצב PDF צמיחה איטית/ירידה בהון העצמי נכשלת; במצב המורחב זוהה החזר הון (דיבידנד/Buyback) ולכן סומנה כ'דגל לבדיקה'."
            else:
                bv_ext_st, bv_ext_note, bv_diff = "fail", f"צמיחת הון עצמי נמוכה מ-10% ({format_pct(eq_cagr, 1)})", ""
        bv_detail = f"הון אחרון: {format_money(eq_latest, ccy, compact=True)} | {_trend_label(eq_up)}"
    else:
        bv_val_str = format_money(eq_latest, ccy, compact=True) if eq_latest is not None else "N/A"
        bv_pdf_st, bv_pdf_note = "na", "אין די שנים לחישוב CAGR להון עצמי"
        bv_ext_st, bv_ext_note, bv_diff = "na", "אין די שנים לחישוב CAGR להון עצמי", ""
        bv_detail = cap_return_str

    metrics.append(
        _make_metric(
            "book_value",
            "הון עצמי (Book Value)",
            bv_val_str,
            bv_detail,
            bv_pdf_st,
            bv_pdf_note,
            bv_ext_st,
            bv_ext_note,
            diff_reason=bv_diff,
        )
    )

    # 8. Cash to Debt Ratio (+ Interest Coverage & Net Debt/EBITDA במצב מורחב)
    cash = safe_float(bs.get("cash")) or 0.0
    debt = safe_float(bs.get("total_debt"))
    ebit_ttm = safe_float(ttm.get("operating_income"))
    interest_ttm = safe_float(ttm.get("interest_expense"))
    ebitda_ttm = safe_float(ttm.get("ebitda"))

    interest_coverage: Optional[float] = None
    if ebit_ttm is not None and interest_ttm is not None and abs(interest_ttm) > 0:
        interest_coverage = ebit_ttm / abs(interest_ttm)

    net_debt_ebitda: Optional[float] = None
    if debt is not None and ebitda_ttm is not None and ebitda_ttm > 0:
        net_debt_ebitda = (debt - cash) / ebitda_ttm

    ext_extra_parts = []
    if interest_coverage is not None:
        ext_extra_parts.append(f"כיסוי ריבית: {format_ratio(interest_coverage, 1, 'x')}")
    if net_debt_ebitda is not None:
        ext_extra_parts.append(f"Net Debt/EBITDA: {format_ratio(net_debt_ebitda, 2, 'x')}")
    ext_extra_str = " | ".join(ext_extra_parts)

    if debt is None:
        c2d_val = "N/A"
        c2d_pdf_st, c2d_pdf_note = "na", "אין נתוני חוב במאזן"
        c2d_ext_st, c2d_ext_note, c2d_diff = "na", "אין נתוני חוב במאזן", ""
        c2d_detail = f"מזומן: {format_money(cash, ccy, compact=True)}"
    elif debt == 0:
        c2d_val = "ללא חוב (∞)"
        c2d_pdf_st, c2d_pdf_note = "pass", "חברה ללא חוב פיננסי"
        c2d_ext_st, c2d_ext_note, c2d_diff = "pass", "חברה ללא חוב פיננסי", ""
        c2d_detail = f"מזומן: {format_money(cash, ccy, compact=True)} | חוב: {format_money(0, ccy)}"
    else:
        c2d = cash / debt
        c2d_val = format_ratio(c2d, 2, "")
        c2d_detail = f"מזומן: {format_money(cash, ccy, compact=True)} / חוב: {format_money(debt, ccy, compact=True)}"
        if ext_extra_str:
            c2d_detail += f" ({ext_extra_str})"

        # מצב PDF (סף בר-בחירה 0.6 עמ' 1 או 0.3 עמ' 2)
        pdf_page_label = "עמוד 1 ב-PDF" if abs(pdf_cash_debt_threshold - 0.6) < 0.01 else "עמוד 2 ב-PDF"
        if c2d >= pdf_cash_debt_threshold:
            c2d_pdf_st = "pass"
            c2d_pdf_note = f"עובר סף PDF ({pdf_cash_debt_threshold:.1f} לפי {pdf_page_label})"
        else:
            c2d_pdf_st = "fail"
            c2d_pdf_note = f"נמוך מסף PDF ({pdf_cash_debt_threshold:.1f} לפי {pdf_page_label})"

        # מצב מורחב (סף 0.6 + Interest Coverage + Net Debt/EBITDA)
        if c2d >= 0.6:
            c2d_ext_st = "pass"
            c2d_ext_note = "עובר סף 0.6" + (f" | {ext_extra_str}" if ext_extra_str else "")
        elif (
            (interest_coverage is not None and interest_coverage >= 5.0)
            and (net_debt_ebitda is not None and net_debt_ebitda <= 2.0)
        ):
            c2d_ext_st = "warn"
            c2d_ext_note = f"מתחת ל-0.6 אך כיסוי ריבית חזק ומינוף נטו נמוך ({ext_extra_str})"
        else:
            c2d_ext_st = "fail"
            c2d_ext_note = "מתחת לסף 0.6" + (f" | {ext_extra_str}" if ext_extra_str else "")

        threshold_mismatch = abs(pdf_cash_debt_threshold - 0.6) > 0.01
        if c2d_pdf_st != c2d_ext_st:
            c2d_diff = f"פער בין סף ה-PDF שנבחר ({pdf_cash_debt_threshold:.1f}) לבין ההערכה המורחבת (סף 0.6 + מדדי חוב/כיסוי ריבית)."
        elif threshold_mismatch:
            c2d_diff = f"נבחר סף {pdf_cash_debt_threshold:.1f} ({pdf_page_label}) בעוד המצב המורחב משתמש בסף 0.6."
        else:
            c2d_diff = ""

    metrics.append(
        _make_metric(
            "cash_to_debt",
            "יחס מזומן לחוב (Cash / Debt)",
            c2d_val,
            c2d_detail,
            c2d_pdf_st,
            c2d_pdf_note,
            c2d_ext_st,
            c2d_ext_note,
            diff_reason=c2d_diff,
            force_diff=(debt is not None and debt > 0 and abs(pdf_cash_debt_threshold - 0.6) > 0.01),
        )
    )

    # 9. Quick Ratio (הבדל בולט בין PDF 0.5-1.0 לבין סטנדרט חשבונאי > 1.0!)
    ca = safe_float(bs.get("current_assets"))
    inv = safe_float(bs.get("inventory")) or 0.0
    cl = safe_float(bs.get("current_liabilities"))
    quick_ratio: Optional[float] = None
    if ca is not None and cl is not None and cl > 0:
        quick_ratio = (ca - inv) / cl

    if quick_ratio is not None:
        qr_val = format_ratio(quick_ratio, 2, "")
        qr_detail = f"(נכסים שוטפים − מלאי) / התחייבויות שוטפות"

        # PDF page 3: 0.5 <= QR <= 1.0
        if 0.5 <= quick_ratio <= 1.0:
            qr_pdf_st = "pass"
            qr_pdf_note = "בטווח ה-PDF (0.5–1.0, עמוד 3)"
        elif quick_ratio > 1.0:
            qr_pdf_st = "fail"
            qr_pdf_note = f"מעל 1.0 — נכשל לפי טווח עמוד 3 ב-PDF (0.5–1.0)!"
        else:
            qr_pdf_st = "fail"
            qr_pdf_note = "מתחת ל-0.5 — נזילות נמוכה"

        # Extended: > 1.0 accounting standard
        if quick_ratio > 1.0:
            qr_ext_st = "pass"
            qr_ext_note = "מעל 1.0 — נזילות בריאה לפי הסטנדרט החשבונאי"
        elif quick_ratio >= 0.8:
            qr_ext_st = "warn"
            qr_ext_note = "בין 0.8 ל-1.0 — גבולי, כדאי לבדוק תנאי אשראי"
        else:
            qr_ext_st = "fail"
            qr_ext_note = "מתחת ל-0.8 — סיכון נזילות"

        qr_diff = ""
        if qr_pdf_st != qr_ext_st:
            if quick_ratio > 1.0:
                qr_diff = "מחלוקת קלאסית! יחס מהיר מעל 1.0 הוא חיובי חשבונאית (עובר במצב מורחב), אך נפסל לפי הנוסח ב-PDF עמ' 3 (0.5–1.0)."
            else:
                qr_diff = "הבדל בהגדרת הסף: PDF (0.5–1.0) מול הסטנדרט החשבונאי (מעל 1.0 במצב מורחב)."
    else:
        qr_val, qr_detail = "N/A", "חסרים נתוני מאזן שוטף"
        qr_pdf_st, qr_pdf_note = "na", "אין די נתונים לחישוב"
        qr_ext_st, qr_ext_note, qr_diff = "na", "אין די נתונים לחישוב", ""

    metrics.append(
        _make_metric(
            "quick_ratio",
            "יחס מהיר (Quick Ratio)",
            qr_val,
            qr_detail,
            qr_pdf_st,
            qr_pdf_note,
            qr_ext_st,
            qr_ext_note,
            diff_reason=qr_diff,
        )
    )

    # 10. Share Dilution (Extended only)
    shares_s = ann.get("diluted_shares") or {}
    share_cagr = calc_cagr(shares_s)
    if share_cagr is not None:
        sd_val = format_pct(share_cagr, 2, signed=True) + " לשנה"
        if share_cagr < -0.005:
            sd_ext_st, sd_ext_note = "pass", "צמצום מניות (Buybacks) — תורם ל-EPS"
        elif share_cagr <= 0.02:
            sd_ext_st, sd_ext_note = "pass", "דילול נמוך/תקין (≤ 2% בשנה)"
        else:
            sd_ext_st, sd_ext_note = "fail", f"דילול עודף (> 2% בשנה): {format_pct(share_cagr, 2, signed=True)}"
        sd_detail = f"על פני {len(shares_s)} שנים"
    else:
        sd_val, sd_detail = "N/A", "חסרה היסטוריית מניות מדוללות"
        sd_ext_st, sd_ext_note = "na", "אין די שנים לחישוב"

    metrics.append(
        _make_metric(
            "share_dilution",
            "דילול מניות שנתי (Share Count Trend)",
            sd_val,
            sd_detail,
            "na",
            "לא נכלל בצ'ק-ליסט המקורי (PDF)",
            sd_ext_st,
            sd_ext_note,
            diff_reason="מדד זה קיים במצב המורחב בלבד ואינו מופיע ב-PDF המקורי.",
            force_diff=True,
        )
    )

    # 11. 10x FCF Valuation Check (10 * FCF_TTM vs Market Cap)
    mcap = safe_float(mkt.get("market_cap_report_ccy"))
    fcf_10y = fcf_ttm * 10.0 if fcf_ttm is not None else None
    p_fcf = (mcap / fcf_ttm) if (mcap is not None and fcf_ttm is not None and fcf_ttm > 0) else None
    fcf10_ratio = (fcf_10y / mcap) if (fcf_10y is not None and mcap is not None and mcap > 0) else None

    if fcf_ttm is not None and mcap is not None and mcap > 0:
        val_10y_str = f"{format_money(fcf_10y, ccy, compact=True)} מול {format_money(mcap, ccy, compact=True)}"
        val_10y_detail = f"מכפיל P/FCF: {format_ratio(p_fcf, 1, 'x') if p_fcf else 'שלילי'}"
        if fcf_ttm <= 0:
            v10_pdf_st, v10_pdf_note = "fail", "FCF שלילי — לא עובר מבחן 10×FCF"
            v10_ext_st, v10_ext_note = "warn", "FCF שלילי — אין משמעות למכפיל P/FCF"
            v10_diff = "ב-PDF נכשל; במצב המורחב מסומן כאזהרה אינפורמטיבית."
        elif fcf10_ratio is not None and fcf10_ratio >= 0.90:
            v10_pdf_st = "pass"
            v10_pdf_note = f"בהנחה! 10×FCF הוא {fcf10_ratio*100:.0f}% משווי השוק"
            v10_ext_st = "info"
            v10_ext_note = f"אינפורמטיבי: P/FCF = {p_fcf:.1f}x (אטרקטיבי)"
            v10_diff = "ב-PDF מוצג כציון עובר; במצב המורחב מוצג כמדד אינפורמטיבי."
        else:
            v10_pdf_st = "fail"
            v10_pdf_note = f"יקר לפי PDF: 10×FCF הוא {fcf10_ratio*100:.0f}% בלבד משווי השוק"
            v10_ext_st = "info"
            v10_ext_note = f"אינפורמטיבי: P/FCF = {p_fcf:.1f}x (לא פוסל אוטומטית חברות צמיחה)"
            v10_diff = "ב-PDF החברה נכשלת כי P/FCF > 11.1x; במצב המורחב מוצג כנתון אינפורמטיבי ללא פסילה אוטומטית."
    else:
        val_10y_str, val_10y_detail = "N/A", "חסר שווי שוק או FCF"
        v10_pdf_st, v10_pdf_note = "na", "אין די נתונים"
        v10_ext_st, v10_ext_note, v10_diff = "na", "אין די נתונים", ""

    metrics.append(
        _make_metric(
            "fcf_10y_valuation",
            "בדיקת FCF ל-10 שנים (10×FCF מול שווי שוק)",
            val_10y_str,
            val_10y_detail,
            v10_pdf_st,
            v10_pdf_note,
            v10_ext_st,
            v10_ext_note,
            diff_reason=v10_diff,
        )
    )

    diffs = [m for m in metrics if m["has_diff"]]

    return {
        "metrics": metrics,
        "roic_series": roic_series,
        "roic_used_fallback_ic": roic_used_fallback_ic,
        "extra_debt_metrics": {
            "interest_coverage": interest_coverage,
            "net_debt_ebitda": net_debt_ebitda,
            "quick_ratio": quick_ratio,
        },
        "fcf_10y_check": {
            "fcf_ttm": fcf_ttm,
            "fcf_10y": fcf_10y,
            "market_cap": mcap,
            "p_fcf": p_fcf,
            "ratio_to_mcap": fcf10_ratio,
        },
        "pdf_summary": _summarize_statuses(metrics, "pdf_status"),
        "ext_summary": _summarize_statuses(metrics, "ext_status"),
        "diff_count": len(diffs),
        "diffs": diffs,
    }


# ---------------------------------------------------------------------------
# DCF, מטריצת רגישות ו-Reverse DCF
# ---------------------------------------------------------------------------

def calculate_dcf(
    base_fcf: Optional[float],
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    projection_years: int,
    shares_outstanding: Optional[float],
    cash: float = 0.0,
    total_debt: float = 0.0,
    current_price: Optional[float] = None,
    include_cash_debt: bool = True,
) -> Dict[str, Any]:
    """מחשב שווי הוגן למניה לפי מודל DCF + טבלת תחזית."""
    if not is_valid_number(base_fcf) or float(base_fcf) <= 0:
        return {"valid": False, "error": "לא ניתן להריץ DCF עם תזרים חופשי (FCF) בסיסי שלילי או חסר."}
    if not is_valid_number(shares_outstanding) or float(shares_outstanding) <= 0:
        return {"valid": False, "error": "חסר מספר מניות תקין לחישוב שווי למניה."}
    if discount_rate <= terminal_growth_rate + 0.001:
        return {"valid": False, "error": "שיעור ההיוון (Discount Rate) חייב להיות גבוה משיעור הצמיחה הסופי."}

    fcf0 = float(base_fcf)
    shares = float(shares_outstanding)
    years = int(projection_years)

    proj_rows: List[Dict[str, float]] = []
    pv_fcf_sum = 0.0
    fcf_t = fcf0
    for yr in range(1, years + 1):
        fcf_t = fcf_t * (1.0 + growth_rate)
        df = (1.0 + discount_rate) ** yr
        pv = fcf_t / df
        pv_fcf_sum += pv
        proj_rows.append({"year": yr, "fcf": fcf_t, "pv": pv})

    terminal_value = fcf_t * (1.0 + terminal_growth_rate) / (discount_rate - terminal_growth_rate)
    pv_terminal = terminal_value / ((1.0 + discount_rate) ** years)

    enterprise_value = pv_fcf_sum + pv_terminal
    net_cash = (float(cash or 0.0) - float(total_debt or 0.0)) if include_cash_debt else 0.0
    equity_value = enterprise_value + net_cash
    fair_value = equity_value / shares

    upside_pct: Optional[float] = None
    margin_of_safety_pct: Optional[float] = None
    if is_valid_number(current_price) and float(current_price) > 0:
        cp = float(current_price)
        upside_pct = (fair_value - cp) / cp
        if fair_value > 0:
            margin_of_safety_pct = (fair_value - cp) / fair_value

    return {
        "valid": True,
        "base_fcf": fcf0,
        "growth_rate": growth_rate,
        "discount_rate": discount_rate,
        "terminal_growth_rate": terminal_growth_rate,
        "projection_years": years,
        "pv_fcf_sum": pv_fcf_sum,
        "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "enterprise_value": enterprise_value,
        "net_cash_adjustment": net_cash,
        "equity_value": equity_value,
        "fair_value_per_share": fair_value,
        "current_price": safe_float(current_price),
        "upside_pct": upside_pct,
        "margin_of_safety_pct": margin_of_safety_pct,
        "projections": proj_rows,
        "include_cash_debt": include_cash_debt,
    }


def build_sensitivity_matrix(
    base_fcf: Optional[float],
    center_growth: float,
    center_discount: float,
    terminal_growth_rate: float,
    projection_years: int,
    shares_outstanding: Optional[float],
    cash: float = 0.0,
    total_debt: float = 0.0,
    include_cash_debt: bool = True,
) -> pd.DataFrame:
    """יוצר מטריצת רגישות 5x5 של שווי הוגן למניה (שורות = Discount, עמודות = Growth)."""
    if not is_valid_number(base_fcf) or float(base_fcf) <= 0 or not is_valid_number(shares_outstanding) or float(shares_outstanding) <= 0:
        return pd.DataFrame()

    g_steps = [-0.04, -0.02, 0.0, 0.02, 0.04]
    r_steps = [-0.02, -0.01, 0.0, 0.01, 0.02]

    growth_vals = [round(max(-0.10, center_growth + dg), 4) for dg in g_steps]
    discount_vals = [round(max(terminal_growth_rate + 0.01, center_discount + dr), 4) for dr in r_steps]
    # שמירה על ערכים ייחודיים ממוינים
    growth_vals = sorted(set(growth_vals))
    discount_vals = sorted(set(discount_vals))

    data: Dict[str, List[Optional[float]]] = {}
    for g in growth_vals:
        col_label = f"{g*100:.1f}%"
        col_vals: List[Optional[float]] = []
        for r in discount_vals:
            res = calculate_dcf(
                base_fcf=base_fcf,
                growth_rate=g,
                discount_rate=r,
                terminal_growth_rate=terminal_growth_rate,
                projection_years=projection_years,
                shares_outstanding=shares_outstanding,
                cash=cash,
                total_debt=total_debt,
                include_cash_debt=include_cash_debt,
            )
            col_vals.append(res["fair_value_per_share"] if res.get("valid") else None)
        data[col_label] = col_vals

    idx_labels = [f"{r*100:.1f}%" for r in discount_vals]
    return pd.DataFrame(data, index=idx_labels)


def calculate_reverse_dcf(
    current_price: Optional[float],
    base_fcf: Optional[float],
    discount_rate: float,
    terminal_growth_rate: float,
    projection_years: int,
    shares_outstanding: Optional[float],
    currency: str,
    cash: float = 0.0,
    total_debt: float = 0.0,
    include_cash_debt: bool = True,
) -> Dict[str, Any]:
    """מחשב נומרית (Bisection) את קצב הצמיחה השנתי ב-FCF שהשוק מתמחר במחיר המניה הנוכחי."""
    if not is_valid_number(current_price) or float(current_price) <= 0:
        return {"valid": False, "error": "חסר מחיר מניה תקין לחישוב Reverse DCF."}
    if not is_valid_number(base_fcf) or float(base_fcf) <= 0:
        return {"valid": False, "error": "לא ניתן לחשב Reverse DCF כאשר ה-FCF הבסיסי שלילי או חסר."}
    if not is_valid_number(shares_outstanding) or float(shares_outstanding) <= 0:
        return {"valid": False, "error": "חסר מספר מניות תקין."}
    if discount_rate <= terminal_growth_rate + 0.001:
        return {"valid": False, "error": "שיעור ההיוון חייב להיות גבוה מקצב הצמיחה הסופי."}

    target = float(current_price)
    lo, hi = -0.35, 1.00

    def _fv(g: float) -> float:
        r = calculate_dcf(
            base_fcf=base_fcf,
            growth_rate=g,
            discount_rate=discount_rate,
            terminal_growth_rate=terminal_growth_rate,
            projection_years=projection_years,
            shares_outstanding=shares_outstanding,
            cash=cash,
            total_debt=total_debt,
            include_cash_debt=include_cash_debt,
        )
        return float(r["fair_value_per_share"]) if r.get("valid") else float("nan")

    fv_lo = _fv(lo)
    fv_hi = _fv(hi)
    if math.isnan(fv_lo) or math.isnan(fv_hi):
        return {"valid": False, "error": "שגיאה נומרית בחישוב Reverse DCF."}

    price_fmt = format_money(target, currency)
    if target < fv_lo:
        return {
            "valid": True,
            "out_of_range": "below",
            "implied_growth": lo,
            "explanation_he": (
                f"המחיר הנוכחי ({price_fmt}) נמוך אפילו משווי החברה בתרחיש התכווצות של {lo*100:.0f}% בשנה "
                f"(בתשואה נדרשת של {discount_rate*100:.1f}%). השוק מתמחר פסימיות קיצונית."
            ),
        }
    if target > fv_hi:
        return {
            "valid": True,
            "out_of_range": "above",
            "implied_growth": hi,
            "explanation_he": (
                f"כדי להצדיק את המחיר היום ({price_fmt}) ולקבל תשואה של {discount_rate*100:.1f}%, "
                f"החברה צריכה לצמוח מעל {hi*100:.0f}% בשנה למשך {projection_years} שנים — תרחיש אופטימי מאוד."
            ),
        }

    mid = 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fv_mid = _fv(mid)
        if abs(fv_mid - target) < 1e-4 * max(1.0, target):
            break
        if fv_mid < target:
            lo = mid
        else:
            hi = mid

    return {
        "valid": True,
        "out_of_range": None,
        "implied_growth": mid,
        "explanation_he": (
            f"כדי להצדיק את המחיר היום ({price_fmt}) ולקבל תשואה שנתית של {discount_rate*100:.1f}%, "
            f"החברה צריכה לצמוח ב-FCF בקצב של {mid*100:.1f}% בשנה למשך {projection_years} השנים הקרובות."
        ),
    }
