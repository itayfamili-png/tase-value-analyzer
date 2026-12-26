"""מחולל דוחות Markdown נקיים ומסודרים בעברית לייצוא עבור NotebookLM או Gemini."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from data_engine import (
    format_money,
    format_pct,
    format_ratio,
    get_maya_url,
    get_tase_security_url,
    safe_float,
)

STATUS_HE: Dict[str, str] = {
    "pass": "עובר ✅",
    "fail": "נכשל ❌",
    "warn": "דגל לבדיקה ⚠️",
    "na": "חסר / לא רלוונטי ➖",
    "info": "אינפורמטיבי ℹ️",
}


def _build_maya_checklist(stock_data: Dict[str, Any], analysis: Dict[str, Any]) -> List[str]:
    """מייצר רשימת נקודות מותאמת אישית לבדיקה בדוח השנתי במאיה (Maya)."""
    items: List[str] = [
        "בדיקת דוח הדירקטוריון (סעיף סיכונים וצבר הזמנות): מהם מנועי הצמיחה המרכזיים ומה הסיכון התחרותי או הרגולטורי המרכזי?",
        "הנהלה והקצאת הון: האם ההנהלה עומדת בתחזיות העבר שלה? כיצד היא משתמשת במזומנים (צמיחה אורגנית, רכישות, דיבידנדים או Buybacks)?",
        "הסכמים מהותיים, תלות בלקוח בודד או בספקים, והשפעת שערי חליפין (דולר/שקל) על שיעור הרווחיות התפעולית.",
    ]

    if stock_data.get("is_unsuitable_sector"):
        items.insert(
            0,
            "⚠️ החברה מסווגת כבנק / ביטוח / פיננסים / נדל\"ן מניב: יש לבדוק מדדים ייעודיים במאיה (ROE, P/B, יחס הלימות הון, או FFO ו-LTV בנדל\"ן).",
        )

    for m in analysis.get("metrics", []):
        k = m["key"]
        if k == "book_value" and m["has_diff"]:
            items.append("הון עצמי (Diff): לבדוק בביאור ההון העצמי במאיה האם הירידה/איטיות נובעת מרכישה עצמית (Buybacks), חלוקת דיבידנד גבוהה או הפסדים.")
        elif k == "cash_to_debt" and m["ext_status"] in ("fail", "warn"):
            items.append("מבנה חוב ואמות מידה פיננסיות (Covenants): לבדוק את לוח סילוקין החוב, ריבית ממוצעת, ומועדי פירעון בשנתיים הקרובות.")
        elif k == "quick_ratio" and m["has_diff"]:
            items.append("נזילות והון חוזר: לבדוק הרכב נכסים שוטפים (לקוחות, מזומן, מלאי) ותנאי אשראי מול ספקים.")
        elif k == "share_dilution" and m["ext_status"] == "fail":
            items.append("דילול מניות: לבדוק את היקף תוכניות האופציות/RSU לעובדים והנפקות הון שהתבצעו בשנים האחרונות.")
        elif k == "fcf" and m["ext_status"] in ("fail", "warn"):
            items.append("תזרים מזומנים חופשי (FCF): להפריד בין CapEx תחזוקתי ל-CapEx צמיחה ולבדוק חריגות בהון החוזר.")
        elif k == "forward_pe" and m["ext_status"] == "na":
            items.append("תחזיות: היות ואין כיסוי אנליסטים זמין ב-Yahoo Finance, כדאי לקרוא מצגת משקיעים אחרונה ודיווחים מיידיים במאיה.")

    return items


def generate_markdown_report(
    stock_data: Dict[str, Any],
    mapping_entry: Optional[Dict[str, Any]],
    analysis: Dict[str, Any],
    dcf_res: Dict[str, Any],
    reverse_dcf_res: Dict[str, Any],
    sensitivity_df: pd.DataFrame,
    active_mode_label: str,
    pdf_cash_debt_threshold: float,
) -> str:
    """מייצר מסמך Markdown שלם בעברית המוכן להעלאה ל-NotebookLM או הדבקה ב-Gemini."""
    cp = stock_data["currency_profile"]
    ccy = cp["report_currency"]
    mkt = stock_data["market"]
    ttm = stock_data["ttm"]
    ann = stock_data["annual"]

    he_name = (mapping_entry or {}).get("hebrew_name") or stock_data["company_name"]
    sec_id = (mapping_entry or {}).get("security_id")
    tase_url = get_tase_security_url(sec_id)
    maya_url = get_maya_url()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines: List[str] = [
        f"# דוח מחקר השקעת ערך — {he_name} ({stock_data['ticker']})",
        "",
        f"- **תאריך הפקה:** {now_str}",
        f"- **שם חברה (Yahoo Finance):** {stock_data['company_name']}",
        f"- **סימול פעיל בניתוח:** `{stock_data['ticker']}`",
    ]
    if sec_id:
        lines.append(f"- **מספר נייר ערך בבורסה (TASE):** `{sec_id}`")
    if mapping_entry and mapping_entry.get("tase_ticker"):
        lines.append(f"- **סימול ת\"א:** `{mapping_entry['tase_ticker']}`")
    if mapping_entry and mapping_entry.get("us_ticker"):
        lines.append(f"- **סימול דואלי בארה\"ב:** `{mapping_entry['us_ticker']}`")
    lines.extend([
        f"- **סקטור / ענף:** {stock_data['sector']} / {stock_data['industry']}",
        f"- **מצב תצוגה פעיל באפליקציה:** {active_mode_label}",
        f"- **סף Cash/Debt במצב PDF:** `{pdf_cash_debt_threshold:.1f}`",
        "",
        "### קישורים ישירים",
    ])
    if tase_url:
        lines.append(f"- [דף הנייר באתר הבורסה (TASE)]({tase_url})")
    lines.append(f"- [דיווחים ודוחות כספיים במאיה (Maya)]({maya_url})")
    lines.append("")

    # אזהרת סקטור
    if stock_data.get("is_unsuitable_sector") and stock_data.get("sector_warning"):
        lines.extend([
            "> **אזהרת סקטור:**",
            f"> {stock_data['sector_warning']}",
            "",
        ])

    # תעודת זהות מטבעית
    lines.extend([
        "## 1. תעודת זהות מטבעית",
        "",
        f"- **מטבע מסחר מקורי:** `{cp['original_trading_currency']}`"
        + (" (זוהו אגורות והומרו לשקלים בחלוקה ב-100)" if cp["price_was_agorot"] else ""),
        f"- **מטבע דוחות כספיים:** `{cp['financial_currency']}`",
        f"- **מטבע מאוחד לכל החישובים בדוח:** `{ccy}`",
        f"- **שער המרה USD/ILS:** `{cp['usd_ils_rate']:.4f}`"
        + (" (fallback)" if cp["fx_is_fallback"] else f" ({cp['fx_source']})"),
        f"- **מחיר מניה נוכחי (במטבע הדוח):** {format_money(cp['price_report_ccy'], ccy)}",
        f"- **שווי שוק נוכחי (במטבע הדוח):** {format_money(cp['market_cap_report_ccy'], ccy, compact=True)}",
        "",
    ])

    # סיכום ציונים
    ps = analysis["pdf_summary"]
    es = analysis["ext_summary"]
    lines.extend([
        "## 2. סיכום צ'ק-ליסט השקעות ערך",
        "",
        f"- **מצב PDF מקורי:** {ps['pass']} עובר | {ps['fail']} נכשל | {ps['warn']} אזהרה | {ps['na']} חסר",
        f"- **מצב מורחב / מותאם:** {es['pass']} עובר | {es['fail']} נכשל | {es['warn']} אזהרה | {es['info']} אינפורמטיבי | {es['na']} חסר",
        f"- **כמות מדדים עם הבדל (Diff):** {analysis['diff_count']}",
        "",
        "| מדד | ערך | פירוט ומגמה | סטטוס PDF מקורי | סטטוס מורחב | פער (Diff) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for m in analysis["metrics"]:
        diff_mark = "⚠️ כן" if m["has_diff"] else "לא"
        lines.append(
            f"| {m['name_he']} | {m['value_display']} | {m['trend_or_detail']} | "
            f"{STATUS_HE.get(m['pdf_status'], m['pdf_status'])} | "
            f"{STATUS_HE.get(m['ext_status'], m['ext_status'])} | {diff_mark} |"
        )
    lines.append("")

    # פירוט הבדלים (Diff)
    if analysis["diffs"]:
        lines.extend(["## 3. פערים והבדלים בין מצב PDF למצב מורחב (Diff)", ""])
        for m in analysis["diffs"]:
            lines.append(f"- **{m['name_he']}:** {m['diff_reason']}")
            lines.append(f"  - מצב PDF: {STATUS_HE.get(m['pdf_status'], '')} — {m['pdf_note']}")
            lines.append(f"  - מצב מורחב: {STATUS_HE.get(m['ext_status'], '')} — {m['ext_note']}")
        lines.append("")

    # טבלת נתונים היסטוריים
    years = sorted(
        set(ann.get("revenue", {}).keys())
        | set(ann.get("eps", {}).keys())
        | set(ann.get("fcf", {}).keys())
        | set(ann.get("equity", {}).keys())
        | set(analysis.get("roic_series", {}).keys())
    )
    if years:
        lines.extend([
            f"## 4. נתונים היסטוריים רב-שנתיים (במטבע `{ccy}`)",
            "",
            "| מדד | " + " | ".join(years) + " | TTM |",
            "| :--- | " + " | ".join(["---:"] * (len(years) + 1)) + " |",
        ])
        roic_s = analysis.get("roic_series", {})
        row_defs = [
            ("הכנסות (Sales)", ann.get("revenue", {}), ttm.get("revenue"), "money_compact"),
            ("רווח למניה (EPS)", ann.get("eps", {}), ttm.get("eps"), "money"),
            ("תזרים חופשי (FCF)", ann.get("fcf", {}), ttm.get("fcf"), "money_compact"),
            ("הון עצמי (Equity)", ann.get("equity", {}), stock_data["latest_bs"].get("equity"), "money_compact"),
            ("ROIC", roic_s, None, "pct"),
            ("מניות מדוללות", ann.get("diluted_shares", {}), mkt.get("shares_outstanding"), "shares"),
        ]
        for label, s_dict, ttm_val, fmt_type in row_defs:
            cells: List[str] = []
            for y in years + ["TTM"]:
                val = ttm_val if y == "TTM" else s_dict.get(y)
                if fmt_type == "money_compact":
                    cells.append(format_money(val, ccy, compact=True))
                elif fmt_type == "money":
                    cells.append(format_money(val, ccy))
                elif fmt_type == "pct":
                    cells.append(format_pct(val, 1))
                else:
                    v = safe_float(val)
                    cells.append(f"{v/1e6:,.2f}M" if v is not None else "N/A")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")

    # הערכת שווי
    f10 = analysis.get("fcf_10y_check", {})
    lines.extend([
        "## 5. הערכת שווי (האם החברה בהנחה?)",
        "",
        "### א. בדיקת FCF ל-10 שנים",
        f"- **FCF TTM:** {format_money(f10.get('fcf_ttm'), ccy, compact=True)}",
        f"- **10 × FCF TTM:** {format_money(f10.get('fcf_10y'), ccy, compact=True)}",
        f"- **שווי שוק:** {format_money(f10.get('market_cap'), ccy, compact=True)}",
        f"- **מכפיל P/FCF:** {format_ratio(f10.get('p_fcf'), 1, 'x')}",
        "",
        "### ב. מודל DCF אינטראקטיבי",
    ])
    if dcf_res.get("valid"):
        lines.extend([
            f"- **FCF בסיסי:** {format_money(dcf_res['base_fcf'], ccy, compact=True)}",
            f"- **תקופת תחזית:** {dcf_res['projection_years']} שנים",
            f"- **קצב צמיחה חזוי (Growth):** {format_pct(dcf_res['growth_rate'], 1)}",
            f"- **שיעור היוון (Discount Rate):** {format_pct(dcf_res['discount_rate'], 1)}",
            f"- **צמיחה סופית (Terminal Growth):** {format_pct(dcf_res['terminal_growth_rate'], 1)}",
            f"- **התאמת מזומן נטו (Cash − Debt):** {format_money(dcf_res['net_cash_adjustment'], ccy, compact=True)}",
            f"- **שווי הוגן למניה (Fair Value):** **{format_money(dcf_res['fair_value_per_share'], ccy)}**",
            f"- **מחיר נוכחי:** {format_money(dcf_res['current_price'], ccy)}",
            f"- **פער מהמחיר הנוכחי (Upside):** {format_pct(dcf_res['upside_pct'], 1, signed=True)}",
            f"- **מרווח ביטחון (Margin of Safety):** {format_pct(dcf_res['margin_of_safety_pct'], 1, signed=True)}",
        ])
    else:
        lines.append(f"- לא חושב: {dcf_res.get('error', 'נתונים חסרים')}")
    lines.append("")

    lines.append("### ג. Reverse DCF")
    if reverse_dcf_res.get("valid"):
        lines.append(f"- {reverse_dcf_res['explanation_he']}")
    else:
        lines.append(f"- לא חושב: {reverse_dcf_res.get('error', 'נתונים חסרים')}")
    lines.append("")

    if sensitivity_df is not None and not sensitivity_df.empty:
        lines.extend([
            f"### ד. מטריצת רגישות — שווי הוגן למניה ({ccy})",
            "",
            "| Discount \\ Growth | " + " | ".join(sensitivity_df.columns) + " |",
            "| :--- | " + " | ".join(["---:"] * len(sensitivity_df.columns)) + " |",
        ])
        for idx_lbl, row in sensitivity_df.iterrows():
            vals = [format_money(v, ccy) if safe_float(v) is not None else "N/A" for v in row.values]
            lines.append(f"| **{idx_lbl}** | " + " | ".join(vals) + " |")
        lines.append("")

    # רשימת בדיקה במאיה
    lines.extend(["## 6. נקודות לבדיקה בדוח השנתי במאיה (Maya)", ""])
    for pt in _build_maya_checklist(stock_data, analysis):
        lines.append(f"- [ ] {pt}")
    lines.extend([
        "",
        "---",
        "*הופק באמצעות TASE Value Analyzer. הדוח מיועד למחקר ולמידה בלבד ואינו מהווה ייעוץ השקעות.*",
    ])

    return "\n".join(lines)
