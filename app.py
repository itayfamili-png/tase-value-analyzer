"""TASE Value Analyzer — אפליקציית Streamlit מלאה בעברית RTL לניתוח השקעות ערך בת"א ובמניות דואליות."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analyzer import (
    analyze_stock,
    build_sensitivity_matrix,
    calculate_dcf,
    calculate_reverse_dcf,
)
from data_engine import (
    convert_currency,
    fetch_stock_data,
    format_money,
    format_pct,
    format_ratio,
    get_currency_symbol,
    get_maya_url,
    get_tase_security_url,
    load_tase_mapping,
    merge_tase_mappings,
    parse_uploaded_mapping_file,
    resolve_stock_query,
    safe_float,
)
from exporter import generate_markdown_report
from tooltips import render_tooltip_html

st.set_page_config(
    page_title="TASE Value Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS מותאם: עברית RTL מלאה + LTR למספרים + Hover Tooltips + הדגשת Diff
# ---------------------------------------------------------------------------
RTL_AND_TOOLTIP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Heebo', 'Segoe UI', Arial, sans-serif;
    direction: rtl;
    text-align: right;
}

/* כיווניות RTL לסרגל צד ותוכן ראשי */
section[data-testid="stSidebar"] {
    direction: rtl;
    text-align: right;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}

/* תיבות קלט, סלקטבוקס וטקסט */
.stTextInput input, .stSelectbox div, .stRadio div, .stExpander {
    direction: rtl;
    text-align: right;
}

/* מניעת היפוך סימני מינוס ונקודות עשרוניות */
.ltr-num {
    direction: ltr;
    unicode-bidi: embed;
    display: inline-block;
    font-variant-numeric: tabular-nums;
}

/* כרטיסי כותרת ו-KPI */
.hero-card {
    background: linear-gradient(135deg, #0F3460 0%, #1B4D89 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 1.25rem 1.6rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(15, 52, 96, 0.14);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    margin: 0 0 0.25rem 0;
    color: #FFFFFF;
}
.hero-sub {
    font-size: 0.95rem;
    opacity: 0.9;
    margin: 0;
}
.hero-price {
    font-size: 1.8rem;
    font-weight: 800;
    color: #FFFFFF;
}
.hero-label {
    font-size: 0.8rem;
    opacity: 0.85;
}

.currency-card {
    background: #F0F6FC;
    border: 1px solid #C6DCF4;
    border-right: 5px solid #1B4D89;
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    margin: 0.75rem 0 1rem 0;
    font-size: 0.92rem;
    overflow: visible;
}
.currency-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 1.2rem;
    margin-top: 0.35rem;
}
.currency-item strong {
    color: #0F3460;
}

.sector-warning {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-right: 6px solid #DC2626;
    border-radius: 10px;
    padding: 0.95rem 1.2rem;
    margin: 0.75rem 0 1rem 0;
    color: #7F1D1D;
    font-size: 0.95rem;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}
.kpi-card-title {
    font-size: 0.82rem;
    color: #64748B;
    font-weight: 600;
    margin-bottom: 0.25rem;
}
.kpi-card-value {
    font-size: 1.45rem;
    font-weight: 800;
    color: #0F172A;
}
.kpi-card-sub {
    font-size: 0.78rem;
    color: #475569;
    margin-top: 0.2rem;
}

/* טבלת צ'ק-ליסט עם הדגשת Diff ואפשרות ל-Tooltip לא חתוך */
.tase-table-wrap {
    width: 100%;
    overflow: visible;
    margin: 0.75rem 0 1.25rem 0;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    background: #FFFFFF;
}
table.tase-table {
    width: 100%;
    border-collapse: collapse;
    direction: rtl;
    text-align: right;
    font-size: 0.91rem;
}
table.tase-table thead th {
    background: #F1F5F9;
    color: #0F172A;
    font-weight: 700;
    padding: 0.7rem 0.75rem;
    border-bottom: 2px solid #CBD5E1;
    white-space: nowrap;
}
table.tase-table tbody td {
    padding: 0.7rem 0.75rem;
    border-bottom: 1px solid #E2E8F0;
    vertical-align: top;
    overflow: visible;
}
table.tase-table tbody tr:last-child td {
    border-bottom: none;
}
table.tase-table tbody tr.diff-row {
    background-color: #FFFBEB !important;
}
table.tase-table tbody tr.diff-row td:first-child {
    border-right: 4px solid #F59E0B;
}
.diff-note {
    display: block;
    margin-top: 0.25rem;
    font-size: 0.78rem;
    color: #92400E;
    background: #FEF3C7;
    padding: 0.2rem 0.45rem;
    border-radius: 4px;
}
.cell-note {
    display: block;
    font-size: 0.76rem;
    color: #475569;
    margin-top: 0.2rem;
    line-height: 1.35;
}

/* תגי סטטוס */
.badge {
    display: inline-block;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    white-space: nowrap;
}
.badge-pass { background: #DCFCE7; color: #166534; }
.badge-fail { background: #FEE2E2; color: #991B1B; }
.badge-warn { background: #FEF3C7; color: #92400E; }
.badge-na   { background: #F1F5F9; color: #475569; }
.badge-info { background: #DBEAFE; color: #1E40AF; }

/* רכיב Hover Tooltip */
.tase-tip {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    cursor: help;
    font-weight: 600;
    color: #0F172A;
    border-bottom: 1px dotted #64748B;
}
.tase-tip-icon {
    color: #1B4D89;
    font-size: 0.88rem;
    font-weight: 700;
}
.tase-tip-box {
    visibility: hidden;
    opacity: 0;
    pointer-events: none;
    position: absolute;
    z-index: 99999;
    top: 125%;
    right: 0;
    width: 310px;
    background: #0F172A;
    color: #F8FAFC;
    text-align: right;
    direction: rtl;
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.28);
    font-weight: 400;
    font-size: 0.81rem;
    line-height: 1.48;
    transition: opacity 0.16s ease;
    white-space: normal;
}
.tase-tip-title {
    font-weight: 700;
    color: #93C5FD;
    font-size: 0.86rem;
    margin-bottom: 0.4rem;
    border-bottom: 1px solid #334155;
    padding-bottom: 0.25rem;
}
.tase-tip-section {
    margin-bottom: 0.35rem;
}
.tase-tip-section strong {
    color: #FDE68A;
}
.tase-tip:hover .tase-tip-box,
.tase-tip:focus .tase-tip-box {
    visibility: visible;
    opacity: 1;
}

/* כרטיס Reverse DCF */
.reverse-dcf-box {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-right: 5px solid #4338CA;
    border-radius: 10px;
    padding: 0.95rem 1.2rem;
    margin: 0.8rem 0 1rem 0;
    font-size: 0.97rem;
    color: #1E1B4B;
}

/* כרטיס 10x FCF */
.info-panel {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.75rem;
}

/* הסרת חיתוך בגלל Streamlit containers */
div[data-testid="stMarkdownContainer"] {
    overflow: visible !important;
}
</style>
"""
st.markdown(RTL_AND_TOOLTIP_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# עזרי תצוגה
# ---------------------------------------------------------------------------

STATUS_META = {
    "pass": ("עובר ✓", "badge-pass"),
    "fail": ("נכשל ✗", "badge-fail"),
    "warn": ("דגל לבדיקה ⚠", "badge-warn"),
    "na": ("אין נתון", "badge-na"),
    "info": ("אינפורמטיבי", "badge-info"),
}


def ltr(text: str) -> str:
    return f'<span class="ltr-num">{html.escape(str(text))}</span>'


def render_badge(status_code: str) -> str:
    label, cls = STATUS_META.get(status_code, ("—", "badge-na"))
    return f'<span class="badge {cls}">{label}</span>'


def render_checklist_table(analysis: Dict[str, Any], view_mode: str) -> str:
    """בונה טבלת HTML מלאה עם Hover Tooltips והדגשת צבע ברורה להבדלים (Diff)."""
    is_diff = view_mode == "diff"
    is_pdf = view_mode == "pdf"

    headers = ["מדד", "ערך נוכחי", "מגמה / פירוט"]
    if is_diff:
        headers.extend(["מצב PDF מקורי", "מצב מורחב / מותאם", "הבדל (Diff)"])
    elif is_pdf:
        headers.append("סטטוס PDF מקורי")
    else:
        headers.append("סטטוס מצב מורחב")

    thead_html = "".join(f"<th>{h}</th>" for h in headers)
    rows_html: List[str] = []

    for m in analysis["metrics"]:
        row_cls = ' class="diff-row"' if (is_diff and m["has_diff"]) else ""
        tip_html = render_tooltip_html(m["key"], m["name_he"])
        val_html = ltr(m["value_display"])
        trend_html = f'<span class="ltr-num" style="direction:rtl;unicode-bidi:plaintext;">{html.escape(m["trend_or_detail"])}</span>'

        if is_diff:
            pdf_cell = f'{render_badge(m["pdf_status"])}<span class="cell-note">{html.escape(m["pdf_note"])}</span>'
            ext_cell = f'{render_badge(m["ext_status"])}<span class="cell-note">{html.escape(m["ext_note"])}</span>'
            if m["has_diff"]:
                diff_cell = f'<span class="badge badge-warn">יש הבדל</span><span class="diff-note">{html.escape(m["diff_reason"])}</span>'
            else:
                diff_cell = '<span style="color:#64748B;font-size:0.82rem;">זהה</span>'
            cells = f"<td>{tip_html}</td><td>{val_html}</td><td>{trend_html}</td><td>{pdf_cell}</td><td>{ext_cell}</td><td>{diff_cell}</td>"
        elif is_pdf:
            pdf_cell = f'{render_badge(m["pdf_status"])}<span class="cell-note">{html.escape(m["pdf_note"])}</span>'
            cells = f"<td>{tip_html}</td><td>{val_html}</td><td>{trend_html}</td><td>{pdf_cell}</td>"
        else:
            ext_cell = f'{render_badge(m["ext_status"])}<span class="cell-note">{html.escape(m["ext_note"])}</span>'
            cells = f"<td>{tip_html}</td><td>{val_html}</td><td>{trend_html}</td><td>{ext_cell}</td>"

        rows_html.append(f"<tr{row_cls}>{cells}</tr>")

    return (
        f'<div class="tase-table-wrap">'
        f'<table class="tase-table">'
        f'<thead><tr>{thead_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        f'</table></div>'
    )


def make_trend_chart(
    series: Dict[str, float],
    title: str,
    currency: str,
    kind: str = "money_compact",
    color: str = "#1B4D89",
    ttm_value: Optional[float] = None,
) -> Optional[go.Figure]:
    """בונה גרף Plotly אינטראקטיבי ונקי למגמה רב-שנתית."""
    items = [(str(k), safe_float(v)) for k, v in (series or {}).items() if safe_float(v) is not None]
    if ttm_value is not None and safe_float(ttm_value) is not None:
        items.append(("TTM", float(ttm_value)))
    if not items:
        return None

    labels = [x[0] for x in items]
    raw_vals = [float(x[1]) for x in items]
    sym = get_currency_symbol(currency)

    if kind == "money_compact":
        max_abs = max(abs(v) for v in raw_vals) if raw_vals else 0
        if max_abs >= 1e9:
            scale, unit = 1e9, f"מיליארדי {sym}"
            text_vals = [f"{v/1e9:,.2f}B {sym}" for v in raw_vals]
        elif max_abs >= 1e6:
            scale, unit = 1e6, f"מיליוני {sym}"
            text_vals = [f"{v/1e6:,.1f}M {sym}" for v in raw_vals]
        else:
            scale, unit = 1.0, sym
            text_vals = [format_money(v, currency, decimals=0) for v in raw_vals]
        y_vals = [v / scale for v in raw_vals]
        y_title = unit
        fig = go.Figure(
            data=[
                go.Bar(
                    x=labels,
                    y=y_vals,
                    text=text_vals,
                    textposition="outside",
                    marker_color=["#0D9488" if lbl == "TTM" else color for lbl in labels],
                    hovertemplate="%{x}: %{text}<extra></extra>",
                )
            ]
        )
    elif kind == "money":
        y_vals = raw_vals
        text_vals = [format_money(v, currency, decimals=2) for v in raw_vals]
        y_title = sym
        fig = go.Figure(
            data=[
                go.Bar(
                    x=labels,
                    y=y_vals,
                    text=text_vals,
                    textposition="outside",
                    marker_color=["#0D9488" if lbl == "TTM" else color for lbl in labels],
                    hovertemplate="%{x}: %{text}<extra></extra>",
                )
            ]
        )
    elif kind == "pct":
        y_vals = [v * 100.0 for v in raw_vals]
        text_vals = [f"{v:,.1f}%" for v in y_vals]
        y_title = "%"
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=labels,
                    y=y_vals,
                    mode="lines+markers+text",
                    text=text_vals,
                    textposition="top center",
                    line=dict(color=color, width=3),
                    marker=dict(size=9),
                    hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
                )
            ]
        )
        fig.add_hline(y=15, line_dash="dash", line_color="#16A34A", annotation_text="יעד 15%")
    else:  # shares
        y_vals = [v / 1e6 for v in raw_vals]
        text_vals = [f"{v:,.2f}M" for v in y_vals]
        y_title = "מיליוני מניות"
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=labels,
                    y=y_vals,
                    mode="lines+markers+text",
                    text=text_vals,
                    textposition="top center",
                    line=dict(color=color, width=3),
                    marker=dict(size=9),
                    hovertemplate="%{x}: %{y:.2f}M מניות<extra></extra>",
                )
            ]
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=14, family="Heebo")),
        yaxis_title=y_title,
        height=310,
        margin=dict(l=20, r=20, t=50, b=30),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Heebo", size=12),
        yaxis=dict(gridcolor="#E2E8F0", zeroline=True, zerolinecolor="#94A3B8"),
    )
    return fig


def make_sensitivity_heatmap(
    sens_df: pd.DataFrame,
    current_price: Optional[float],
    currency: str,
) -> go.Figure:
    """מצייר Heatmap של מטריצת הרגישות עם מחיר הוגן ומטבע מפורש בכל תא."""
    z_vals = sens_df.values.astype(float)
    text_matrix = [
        [format_money(v, currency, decimals=1) if safe_float(v) is not None else "N/A" for v in row]
        for row in z_vals
    ]

    z_mid = float(current_price) if (current_price and current_price > 0) else float(np.nanmedian(z_vals))
    colorscale = [
        [0.0, "#FCA5A5"],
        [0.45, "#FEF3C7"],
        [0.55, "#DCFCE7"],
        [1.0, "#4ADE80"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(sens_df.columns),
            y=list(sens_df.index),
            text=text_matrix,
            texttemplate="%{text}",
            textfont={"size": 12, "family": "Heebo"},
            colorscale=colorscale,
            zmid=z_mid,
            hovertemplate="Growth: %{x}<br>Discount: %{y}<br>שווי הוגן: %{text}<extra></extra>",
            colorbar=dict(title=get_currency_symbol(currency)),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"מטריצת רגישות: שווי הוגן למניה ({get_currency_symbol(currency)}) — ציר X: צמיחה | ציר Y: שיעור היוון",
            x=0.5,
            xanchor="center",
            font=dict(size=14, family="Heebo"),
        ),
        xaxis_title="קצב צמיחה חזוי (Growth Rate)",
        yaxis_title="שיעור היוון (Discount Rate)",
        height=360,
        margin=dict(l=30, r=20, t=55, b=40),
        font=dict(family="Heebo", size=12),
    )
    return fig


# ---------------------------------------------------------------------------
# אתחול מיפוי מניות ב-session_state
# ---------------------------------------------------------------------------
if "tase_mapping" not in st.session_state:
    st.session_state["tase_mapping"] = load_tase_mapping()

mapping: List[Dict[str, Any]] = st.session_state["tase_mapping"]

# ---------------------------------------------------------------------------
# סרגל צד (Sidebar)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 TASE Value Analyzer")
    st.caption("ניתוח השקעות ערך למניות ת\"א ומניות דואליות")
    st.divider()

    # 1. בחירה מהירה מתוך המיפוי
    def _format_option(entry: Dict[str, Any]) -> str:
        dual = f" / {entry['us_ticker']}" if entry.get("us_ticker") else ""
        tase = entry.get("tase_ticker") or ""
        sid = entry.get("security_id") or "—"
        return f"{entry.get('hebrew_name', '')} ({tase}{dual}) • #{sid}"

    options = [_format_option(e) for e in mapping]
    selected_idx = st.selectbox(
        "בחירה מהירה (ת\"א טכנולוגיה / תעשייה)",
        options=range(len(mapping)),
        format_func=lambda i: options[i] if mapping else "",
        index=0,
    ) if mapping else 0

    # 2. חיפוש ידני לפי 4 פרמטרים
    manual_query = st.text_input(
        "או חיפוש ידני (מס' נייר / שם בעברית / סימול .TA / סימול ארה\"ב)",
        value="",
        placeholder="למשל: 1081124 | חילן | MTRX | NVMI",
    )

    if manual_query.strip():
        resolved = resolve_stock_query(manual_query.strip(), mapping)
        if resolved is None:
            st.error(
                f"לא נמצאה מניה עבור '{manual_query.strip()}'. "
                "אם הזנת מספר נייר ערך שאינו במיפוי המובנה, ניתן להעלות למטה קובץ CSV/Excel מעודכן מאתר הבורסה או להזין סימול."
            )
            st.stop()
    else:
        resolved = dict(mapping[selected_idx]) if mapping else None

    if resolved is None:
        st.warning("בחר מניה כדי להתחיל.")
        st.stop()

    # 3. מתג בחירת מקור למניה דואלית
    tase_tk = resolved.get("tase_ticker")
    us_tk = resolved.get("us_ticker")
    if tase_tk and us_tk:
        st.info("💡 זוהי מניה דואלית! מומלץ למשוך מהטיקר האמריקאי כאשר היסטוריית הדוחות וסיקור האנליסטים עשירים יותר ב-Yahoo Finance.")
        source_choice = st.radio(
            "בחר מקור נתונים למניה הדואלית:",
            options=[f"🇺🇸 ארה\"ב (מומלץ): {us_tk}", f"🇮🇱 תל אביב: {tase_tk}"],
            index=0,
        )
        active_ticker = us_tk if source_choice.startswith("🇺🇸") else tase_tk
    else:
        active_ticker = us_tk or tase_tk or ""

    st.divider()

    # 4. מתג 3 מצבי תצוגה
    view_mode_label = st.radio(
        "מצב חישוב ותצוגה:",
        options=[
            "השוואה והדגשת הבדלים (שניהם יחד)",
            "צ'ק-ליסט מקורי (PDF)",
            "מצב מורחב / מותאם",
        ],
        index=0,
    )
    if view_mode_label.startswith("השוואה"):
        view_mode = "diff"
    elif "PDF" in view_mode_label:
        view_mode = "pdf"
    else:
        view_mode = "extended"

    # 5. סף Cash/Debt למצב PDF
    pdf_c2d_choice = st.radio(
        "סף Cash / Debt במצב PDF:",
        options=["0.6 (לפי עמוד 1 ב-PDF)", "0.3 (לפי עמוד 2 ב-PDF)"],
        index=0,
        help="קיים פער פנימי במסמך המקורי בין עמוד 1 (0.6) לבין עמוד 2 (0.3).",
    )
    pdf_cash_debt_threshold = 0.6 if pdf_c2d_choice.startswith("0.6") else 0.3

    st.divider()

    # 6. העלאת קובץ מיפוי CSV / Excel מעודכן מאתר הבורסה
    with st.expander("📤 הרחבת רשימת המניות (CSV / Excel)"):
        st.caption("ניתן להעלות קובץ ניירות ערך מאתר הבורסה (תומך בעמודות בעברית ובאנגלית) כדי להוסיף או לעדכן את המיפוי בזמן ריצה.")
        uploaded_file = st.file_uploader(
            "בחר קובץ CSV או XLSX",
            type=["csv", "xlsx"],
            key="mapping_uploader",
        )
        if uploaded_file is not None:
            file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.get("last_uploaded_sig") != file_sig:
                try:
                    updates = parse_uploaded_mapping_file(uploaded_file.getvalue(), uploaded_file.name)
                    merged, added, updated = merge_tase_mappings(mapping, updates)
                    st.session_state["tase_mapping"] = merged
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.success(f"המיפוי עודכן! נוספו {added} מניות, עודכנו {updated}.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"שגיאה בקריאת הקובץ: {exc}")

    if st.button("🔄 רענן נתוני מניה (נקה מטמון)", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# שליפת נתונים וניתוח
# ---------------------------------------------------------------------------
if not active_ticker:
    st.error("לא נמצא סימול תקין למניה שנבחרה.")
    st.stop()

with st.spinner(f"שולף ומנרמל נתונים עבור {active_ticker}..."):
    try:
        stock_data = fetch_stock_data(active_ticker, mapping_sector=resolved.get("sector", ""))
    except Exception as exc:
        st.error(f"שגיאה בשליפת הנתונים עבור `{active_ticker}`: {exc}")
        st.stop()

analysis = analyze_stock(stock_data, pdf_cash_debt_threshold=pdf_cash_debt_threshold)
cp = stock_data["currency_profile"]
report_ccy = cp["report_currency"]
mkt = stock_data["market"]
he_name = resolved.get("hebrew_name") or stock_data["company_name"]
sec_id = resolved.get("security_id")
tase_url = get_tase_security_url(sec_id)
maya_url = get_maya_url()

# ---------------------------------------------------------------------------
# כותרת ראשית + קישורים ישירים
# ---------------------------------------------------------------------------
price_display_main = format_money(cp["price_report_ccy"], report_ccy)
mcap_display_main = format_money(cp["market_cap_report_ccy"], report_ccy, compact=True)
orig_price_note = ""
if cp["price_was_agorot"] and cp["raw_price"] is not None:
    orig_price_note = (
        f"מקור: {ltr(format_money(cp['raw_price'], 'ILA', decimals=0))} "
        f"← {ltr(format_money(cp['price_trading_normalized'], 'ILS'))}"
    )
elif cp["trading_currency_normalized"] != report_ccy:
    orig_price_note = f"במטבע מסחר: {ltr(format_money(cp['price_trading_normalized'], cp['trading_currency_normalized']))}"

hero_html = (
    f'<div class="hero-card">'
    f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:1rem;">'
    f'<div>'
    f'<div class="hero-title">{html.escape(he_name)} ({ltr(stock_data["ticker"])})</div>'
    f'<p class="hero-sub">{html.escape(stock_data["company_name"])} • סקטור: {html.escape(stock_data["sector"])} • '
    f'מס׳ נייר: {ltr(sec_id or "לא ידוע")}</p>'
    f'</div>'
    f'<div style="text-align:left;">'
    f'<div class="hero-label">מחיר מניה (במטבע הדוח)</div>'
    f'<div class="hero-price">{ltr(price_display_main)}</div>'
    f'<div class="hero-label">שווי שוק: {ltr(mcap_display_main)}{(" | " + orig_price_note) if orig_price_note else ""}</div>'
    f'</div>'
    f'</div>'
    f'</div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

link_cols = st.columns([1, 1, 2])
with link_cols[0]:
    if tase_url:
        st.link_button("🏛️ דף הנייר באתר הבורסה (TASE)", tase_url, use_container_width=True)
    else:
        st.button("🏛️ דף הנייר באתר הבורסה (חסר מס׳ נייר)", disabled=True, use_container_width=True)
with link_cols[1]:
    st.link_button("📑 דיווחים ודוחות במאיה (Maya)", maya_url, use_container_width=True)

# ---------------------------------------------------------------------------
# אזהרת סקטור (בנקים / ביטוח / נדל"ן מניב / REIT)
# ---------------------------------------------------------------------------
if stock_data.get("is_unsuitable_sector") and stock_data.get("sector_warning"):
    st.markdown(
        f'<div class="sector-warning"><strong>⚠️ אזהרת סקטור חשובה:</strong> {html.escape(stock_data["sector_warning"])}</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# תעודת זהות מטבעית
# ---------------------------------------------------------------------------
agorot_text = "כן (הומר מאג' ל-₪ ÷ 100)" if cp["price_was_agorot"] else "לא"
fx_note = " (fallback)" if cp["fx_is_fallback"] else ""
fx_rate_str = f"{cp['usd_ils_rate']:.4f}"
currency_card_html = (
    f'<div class="currency-card">'
    f'<div>{render_tooltip_html("currency_id", "תעודת זהות מטבעית")}</div>'
    f'<div class="currency-grid">'
    f'<div class="currency-item"><strong>מטבע מסחר מקורי:</strong> {ltr(cp["original_trading_currency"])}</div>'
    f'<div class="currency-item"><strong>נרמול אגורות:</strong> {agorot_text}</div>'
    f'<div class="currency-item"><strong>מטבע דוחות כספיים:</strong> {ltr(cp["financial_currency"])} ({ltr(get_currency_symbol(cp["financial_currency"]))})</div>'
    f'<div class="currency-item"><strong>מטבע מאוחד לכל החישובים:</strong> {ltr(report_ccy)} ({ltr(get_currency_symbol(report_ccy))})</div>'
    f'<div class="currency-item"><strong>שער USD/ILS להמרה:</strong> {ltr(fx_rate_str)}{fx_note}</div>'
    f'</div>'
    f'</div>'
)
st.markdown(currency_card_html, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# כרטיסי סיכום ציונים
# ---------------------------------------------------------------------------
ps = analysis["pdf_summary"]
es = analysis["ext_summary"]
ps_score_str = f"{ps['pass']} / {ps['scored_total']}"
es_score_str = f"{es['pass']} / {es['scored_total']}"
score_cols = st.columns(4)
with score_cols[0]:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-card-title">ציון צ׳ק-ליסט מקורי (PDF)</div>'
        f'<div class="kpi-card-value" style="color:#1B4D89;">{ltr(ps_score_str)}</div>'
        f'<div class="kpi-card-sub">עובר: {ps["pass"]} • נכשל: {ps["fail"]} • חסר: {ps["na"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
with score_cols[1]:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-card-title">ציון מצב מורחב / מותאם</div>'
        f'<div class="kpi-card-value" style="color:#0D9488;">{ltr(es_score_str)}</div>'
        f'<div class="kpi-card-sub">עובר: {es["pass"]} • דגל לבדיקה: {es["warn"]} • נכשל: {es["fail"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
with score_cols[2]:
    diff_color = "#D97706" if analysis["diff_count"] > 0 else "#16A34A"
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-card-title">פערים בין המצבים (Diff)</div>'
        f'<div class="kpi-card-value" style="color:{diff_color};">{ltr(str(analysis["diff_count"]))}</div>'
        f'<div class="kpi-card-sub">מודגשים בצהוב בטבלה למטה</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
with score_cols[3]:
    f10 = analysis["fcf_10y_check"]
    pfcf_str = format_ratio(f10.get("p_fcf"), 1, "x") if f10.get("p_fcf") else "N/A"
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-card-title">מכפיל P/FCF (TTM)</div>'
        f'<div class="kpi-card-value">{ltr(pfcf_str)}</div>'
        f'<div class="kpi-card-sub">10×FCF: {ltr(format_money(f10.get("fcf_10y"), report_ccy, compact=True))}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# טבלת הצ'ק-ליסט + Hover Tooltips + Diff
# ---------------------------------------------------------------------------
st.markdown("### 📋 טבלת מדדי ערך (רחף עם העכבר על שם מדד או ⓘ להסבר מלא)")
st.markdown(render_checklist_table(analysis, view_mode), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# גרפי מגמות אינטראקטיביים (Plotly)
# ---------------------------------------------------------------------------
st.markdown("### 📈 מגמות פיננסיות רב-שנתיות")
ann = stock_data["annual"]
ttm = stock_data["ttm"]

chart_specs = [
    ("הכנסות / מכירות (Sales)", ann.get("revenue"), "money_compact", "#1B4D89", ttm.get("revenue")),
    ("רווח למניה (Diluted EPS)", ann.get("eps"), "money", "#7C3AED", ttm.get("eps")),
    ("תזרים מזומנים חופשי (FCF)", ann.get("fcf"), "money_compact", "#059669", ttm.get("fcf")),
    ("תשואה על ההון המושקע (ROIC)", analysis.get("roic_series"), "pct", "#D97706", None),
    ("הון עצמי (Book Value)", ann.get("equity"), "money_compact", "#2563EB", stock_data["latest_bs"].get("equity")),
    ("מספר מניות מדוללות (Diluted Shares)", ann.get("diluted_shares"), "shares", "#DC2626", None),
]

g_cols = st.columns(2)
plotted_any = False
for idx, (title, s_data, kind, color, ttm_v) in enumerate(chart_specs):
    fig = make_trend_chart(s_data or {}, title, report_ccy, kind=kind, color=color, ttm_value=ttm_v)
    if fig is not None:
        plotted_any = True
        with g_cols[idx % 2]:
            st.plotly_chart(fig, use_container_width=True)
if not plotted_any:
    st.info("אין מספיק נתונים היסטוריים להצגת גרפים עבור מניה זו.")

# ---------------------------------------------------------------------------
# הערכת שווי ("האם החברה בהנחה?")
# ---------------------------------------------------------------------------
st.divider()
st.markdown("## 💰 הערכת שווי — האם החברה בהנחה?")

# א. בדיקת 10x FCF
f10 = analysis["fcf_10y_check"]
fcf_10_metric = next((m for m in analysis["metrics"] if m["key"] == "fcf_10y_valuation"), None)
if fcf_10_metric:
    st.markdown(
        f'<div class="info-panel">'
        f'<div>{render_tooltip_html("fcf_10y_valuation", "בדיקת FCF ל-10 שנים (10×FCF מול שווי שוק)")}</div>'
        f'<div style="margin-top:0.45rem;display:flex;flex-wrap:wrap;gap:1.5rem;">'
        f'<span><strong>FCF TTM:</strong> {ltr(format_money(f10.get("fcf_ttm"), report_ccy, compact=True))}</span>'
        f'<span><strong>10 × FCF TTM:</strong> {ltr(format_money(f10.get("fcf_10y"), report_ccy, compact=True))}</span>'
        f'<span><strong>שווי שוק:</strong> {ltr(format_money(f10.get("market_cap"), report_ccy, compact=True))}</span>'
        f'<span><strong>מכפיל P/FCF:</strong> {ltr(format_ratio(f10.get("p_fcf"), 1, "x"))}</span>'
        f'<span><strong>מצב PDF:</strong> {render_badge(fcf_10_metric["pdf_status"])}</span>'
        f'<span><strong>מצב מורחב:</strong> {render_badge(fcf_10_metric["ext_status"])}</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ב. מחשבון DCF אינטראקטיבי
st.markdown(
    f'### {render_tooltip_html("dcf", "מחשבון DCF אינטראקטיבי (תזרים מזומנים מהוון)")}',
    unsafe_allow_html=True,
)

raw_fcf_ttm = safe_float(ttm.get("fcf"))
raw_shares = safe_float(mkt.get("shares_outstanding"))
raw_cash = safe_float(stock_data["latest_bs"].get("cash")) or 0.0
raw_debt = safe_float(stock_data["latest_bs"].get("total_debt")) or 0.0
current_price_val = safe_float(cp.get("price_report_ccy"))

# ברירת מחדל לקצב צמיחה מתוך נתוני עבר (מוגבל לטווח שפוי)
dcf_col_left, dcf_col_right = st.columns([1.05, 1.35])

with dcf_col_left:
    proj_years = st.radio("תקופת תחזית (שנים):", options=[5, 10], index=0, horizontal=True)
    growth_pct = st.slider("קצב צמיחה שנתי חזוי ב-FCF (Growth %):", min_value=-5.0, max_value=40.0, value=12.0, step=0.5)
    discount_pct = st.slider(
        "שיעור היוון / תשואה נדרשת (Discount Rate %):",
        min_value=6.0,
        max_value=25.0,
        value=15.0,
        step=0.5,
        help="בצ'ק-ליסט המקורי (PDF) מומלץ שיעור היוון של 10%–20%.",
    )
    term_growth_pct = st.slider("צמיחה סופית (Terminal Growth %):", min_value=1.0, max_value=5.0, value=2.5, step=0.25)
    include_cash_debt = st.checkbox("כלול התאמת מזומן נטו (Cash − Debt) בשווי ההון העצמי", value=True)

    base_fcf_for_dcf = raw_fcf_ttm
    if base_fcf_for_dcf is None or base_fcf_for_dcf <= 0:
        st.warning(f"FCF TTM הנוכחי אינו חיובי ({format_money(raw_fcf_ttm, report_ccy, compact=True)}). ניתן להזין FCF מייצג לבדיקת תרחיש:")
        override_fcf = st.number_input(
            f"FCF בסיסי ידני ({get_currency_symbol(report_ccy)}):",
            min_value=0.0,
            value=0.0,
            step=1_000_000.0,
        )
        base_fcf_for_dcf = override_fcf if override_fcf > 0 else None

dcf_res = calculate_dcf(
    base_fcf=base_fcf_for_dcf,
    growth_rate=growth_pct / 100.0,
    discount_rate=discount_pct / 100.0,
    terminal_growth_rate=term_growth_pct / 100.0,
    projection_years=proj_years,
    shares_outstanding=raw_shares,
    cash=raw_cash,
    total_debt=raw_debt,
    current_price=current_price_val,
    include_cash_debt=include_cash_debt,
)

reverse_dcf_res = calculate_reverse_dcf(
    current_price=current_price_val,
    base_fcf=base_fcf_for_dcf,
    discount_rate=discount_pct / 100.0,
    terminal_growth_rate=term_growth_pct / 100.0,
    projection_years=proj_years,
    shares_outstanding=raw_shares,
    currency=report_ccy,
    cash=raw_cash,
    total_debt=raw_debt,
    include_cash_debt=include_cash_debt,
)

sens_df = build_sensitivity_matrix(
    base_fcf=base_fcf_for_dcf,
    center_growth=growth_pct / 100.0,
    center_discount=discount_pct / 100.0,
    terminal_growth_rate=term_growth_pct / 100.0,
    projection_years=proj_years,
    shares_outstanding=raw_shares,
    cash=raw_cash,
    total_debt=raw_debt,
    include_cash_debt=include_cash_debt,
)

with dcf_col_right:
    if dcf_res.get("valid"):
        fv = dcf_res["fair_value_per_share"]
        fv_fmt = format_money(fv, report_ccy)
        fv_alt = ""
        if report_ccy == "USD":
            fv_ils = convert_currency(fv, "USD", "ILS", cp["usd_ils_rate"])
            fv_alt = f" (כ-{format_money(fv_ils, 'ILS')})"

        upside = dcf_res.get("upside_pct")
        mos = dcf_res.get("margin_of_safety_pct")
        up_color = "#16A34A" if (upside is not None and upside >= 0) else "#DC2626"

        res_cols = st.columns(3)
        with res_cols[0]:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-card-title">שווי הוגן למניה (Fair Value)</div>'
                f'<div class="kpi-card-value" style="color:#1B4D89;">{ltr(fv_fmt)}</div>'
                f'<div class="kpi-card-sub">{ltr(fv_alt) if fv_alt else "במטבע הדוח"}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with res_cols[1]:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-card-title">פער מהמחיר הנוכחי (Upside)</div>'
                f'<div class="kpi-card-value" style="color:{up_color};">{ltr(format_pct(upside, 1, signed=True))}</div>'
                f'<div class="kpi-card-sub">מחיר נוכחי: {ltr(format_money(current_price_val, report_ccy))}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with res_cols[2]:
            mos_color = "#16A34A" if (mos is not None and mos >= 0.2) else ("#D97706" if (mos is not None and mos >= 0) else "#DC2626")
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-card-title">{render_tooltip_html("margin_of_safety", "מרווח ביטחון")}</div>'
                f'<div class="kpi-card-value" style="color:{mos_color};">{ltr(format_pct(mos, 1, signed=True))}</div>'
                f'<div class="kpi-card-sub">יעד מקובל: 20%–30%+</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Reverse DCF
        if reverse_dcf_res.get("valid"):
            st.markdown(
                f'<div class="reverse-dcf-box">'
                f'<div>{render_tooltip_html("reverse_dcf", "🔄 Reverse DCF — מה השוק מתמחר היום?")}</div>'
                f'<div style="margin-top:0.35rem;font-weight:600;">{html.escape(reverse_dcf_res["explanation_he"])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # מטריצת רגישות Heatmap
        if not sens_df.empty:
            st.plotly_chart(
                make_sensitivity_heatmap(sens_df, current_price_val, report_ccy),
                use_container_width=True,
            )
    else:
        st.warning(dcf_res.get("error", "לא ניתן לחשב DCF עם הנתונים הנוכחיים."))

# ---------------------------------------------------------------------------
# ייצוא דוח Markdown למחקר (NotebookLM / Gemini)
# ---------------------------------------------------------------------------
st.divider()
st.markdown("### 📥 ייצוא דוח מחקר (NotebookLM / Gemini)")
md_report = generate_markdown_report(
    stock_data=stock_data,
    mapping_entry=resolved,
    analysis=analysis,
    dcf_res=dcf_res,
    reverse_dcf_res=reverse_dcf_res,
    sensitivity_df=sens_df,
    active_mode_label=view_mode_label,
    pdf_cash_debt_threshold=pdf_cash_debt_threshold,
)
safe_filename = f"TASE_Value_Report_{stock_data['ticker'].replace('.', '_')}.md"
st.download_button(
    label="📥 ייצוא דוח Markdown למחקר",
    data=md_report.encode("utf-8"),
    file_name=safe_filename,
    mime="text/markdown",
    type="primary",
    use_container_width=False,
)

st.caption("TASE Value Analyzer • הנתונים נשלפים מ-Yahoo Finance ומוצגים למטרות מחקר ולימוד בלבד.")
