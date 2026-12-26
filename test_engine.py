"""בדיקות אוטומטיות עבור מנוע הנתונים, נרמול המטבעות, Diff Engine, DCF ו-Exporter."""

from __future__ import annotations

import io
import sys
import zipfile

# Fix Windows console encoding for Hebrew output
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from analyzer import (
    analyze_stock,
    build_sensitivity_matrix,
    calculate_dcf,
    calculate_reverse_dcf,
)
from data_engine import (
    detect_unsuitable_sector,
    fetch_stock_data,
    format_money,
    load_tase_mapping,
    merge_tase_mappings,
    parse_uploaded_mapping_file,
    resolve_stock_query,
)
from exporter import generate_markdown_report
from tooltips import TOOLTIPS, render_tooltip_html


def test_mapping_and_upload() -> None:
    print("[1/5] בדיקת מיפוי מניות, חיפוש (4 אופנים) והעלאת CSV/XLSX...")
    mapping = load_tase_mapping()
    assert len(mapping) >= 25, f"Expected >= 25 mapped stocks, got {len(mapping)}"

    # 1. security_id
    r_sid = resolve_stock_query("1081124", mapping)
    assert r_sid and r_sid["tase_ticker"] == "ESLT.TA" and r_sid["us_ticker"] == "ESLT"

    # 2. Hebrew name
    assert resolve_stock_query("אלביט", mapping)["tase_ticker"] == "ESLT.TA"
    assert resolve_stock_query("חילן", mapping)["tase_ticker"] == "HLAN.TA"

    # 3. TASE ticker (with and without .TA)
    assert resolve_stock_query("HLAN.TA", mapping)["security_id"] == "426015"
    assert resolve_stock_query("MTRX", mapping)["tase_ticker"] == "MTRX.TA"

    # 4. US dual ticker
    assert resolve_stock_query("ESLT", mapping)["security_id"] == "1081124"
    assert resolve_stock_query("NVMI", mapping)["tase_ticker"] == "NVMI.TA"

    # CSV UTF-8 Hebrew upload
    csv_utf8 = "מספר נייר,שם נייר,סימול,סקטור\n999999,חברת בדיקה,TESTX,Technology\n".encode("utf-8-sig")
    parsed_utf8 = parse_uploaded_mapping_file(csv_utf8, "tase.csv")
    assert len(parsed_utf8) == 1 and parsed_utf8[0]["tase_ticker"] == "TESTX.TA"

    # CSV CP1255 Hebrew upload
    csv_cp1255 = "מספר נייר,שם נייר,סימול,סקטור\n888888,בדיקה עברית,HEBTST,Industrials\n".encode("cp1255")
    parsed_cp1255 = parse_uploaded_mapping_file(csv_cp1255, "tase_cp1255.csv")
    assert len(parsed_cp1255) == 1 and parsed_cp1255[0]["security_id"] == "888888"

    # Minimal in-memory XLSX upload (stdlib fallback)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<si><t>security_id</t></si><si><t>hebrew_name</t></si><si><t>tase_ticker</t></si>'
            '<si><t>777777</t></si><si><t>נייר אקסל</t></si><si><t>XLST</t></si>'
            '</sst>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>3</v></c><c r="B2" t="s"><v>4</v></c><c r="C2" t="s"><v>5</v></c></row>'
            '</sheetData>'
            '</worksheet>',
        )
    parsed_xlsx = parse_uploaded_mapping_file(buf.getvalue(), "mock.xlsx")
    assert len(parsed_xlsx) == 1 and parsed_xlsx[0]["tase_ticker"] == "XLST.TA"

    merged, added, updated = merge_tase_mappings(mapping, parsed_utf8 + parsed_xlsx)
    assert added == 2 and len(merged) == len(mapping) + 2
    print("  ✓ מיפוי, חיפוש ו-CSV/XLSX עברו בהצלחה.")


def test_tooltips_and_sector_detection() -> None:
    print("[2/5] בדיקת Tooltips וזיהוי סקטור פיננסי/נדל\"ן...")
    for key in (
        "trailing_pe", "forward_pe", "roic", "sales", "eps", "fcf",
        "book_value", "cash_to_debt", "quick_ratio", "share_dilution",
        "fcf_10y_valuation", "dcf", "margin_of_safety", "reverse_dcf", "currency_id",
    ):
        assert key in TOOLTIPS, f"Missing tooltip key: {key}"
        rendered = render_tooltip_html(key)
        assert "מה זה?" in rendered and "מה זה אומר לנו?" in rendered and "השאיפה שלנו:" in rendered

    bad_bank, warn_bank = detect_unsuitable_sector("Financial Services", "Banks - Regional")
    assert bad_bank and warn_bank
    bad_reit, warn_reit = detect_unsuitable_sector("Real Estate", "REIT - Retail")
    assert bad_reit and warn_reit
    bad_tech, _ = detect_unsuitable_sector("Technology", "Semiconductors")
    assert not bad_tech
    print("  ✓ Tooltips וזיהוי סקטור עברו בהצלחה.")


def test_diff_mode_logic() -> None:
    print("[3/5] בדיקת לוגיקת Diff (Quick Ratio > 1.0, Cash/Debt 0.6 vs 0.3, Book Value buybacks)...")
    synth = {
        "ticker": "SYNTH.TA",
        "company_name": "Synthetic Co",
        "sector": "Technology",
        "industry": "Software",
        "is_unsuitable_sector": False,
        "sector_warning": None,
        "currency_profile": {"report_currency": "ILS", "price_report_ccy": 100.0, "market_cap_report_ccy": 1_000_000_000.0},
        "market": {"price_report_ccy": 100.0, "market_cap_report_ccy": 1_000_000_000.0, "shares_outstanding": 10_000_000.0, "trailing_pe": 15.0, "forward_pe": 12.0, "forward_eps": 8.33},
        "ttm": {"revenue": 500e6, "operating_income": 100e6, "net_income": 66e6, "interest_expense": -5e6, "ebitda": 120e6, "eps": 6.6, "fcf": 70e6, "fcf_source": "test"},
        "latest_bs": {"cash": 45e6, "total_debt": 100e6, "current_assets": 250e6, "inventory": 20e6, "current_liabilities": 100e6, "equity": 300e6},
        "annual": {
            "revenue": {"2021": 300e6, "2022": 360e6, "2023": 430e6, "2024": 500e6},
            "operating_income": {"2021": 50e6, "2022": 65e6, "2023": 80e6, "2024": 100e6},
            "ebit": {"2021": 50e6, "2022": 65e6, "2023": 80e6, "2024": 100e6},
            "pretax_income": {"2021": 45e6, "2022": 60e6, "2023": 75e6, "2024": 95e6},
            "tax_provision": {"2021": 10e6, "2022": 13e6, "2023": 17e6, "2024": 22e6},
            "eps": {"2021": 3.5, "2022": 4.4, "2023": 5.5, "2024": 6.6},
            "fcf": {"2021": 40e6, "2022": 50e6, "2023": 60e6, "2024": 70e6},
            "equity": {"2021": 310e6, "2022": 308e6, "2023": 304e6, "2024": 300e6},
            "total_debt": {"2021": 100e6, "2022": 100e6, "2023": 100e6, "2024": 100e6},
            "cash": {"2021": 45e6, "2022": 45e6, "2023": 45e6, "2024": 45e6},
            "buybacks": {"2021": -20e6, "2022": -20e6, "2023": -20e6, "2024": -20e6},
            "dividends_paid": {"2021": -10e6, "2022": -10e6, "2023": -10e6, "2024": -10e6},
            "diluted_shares": {"2021": 10.5e6, "2022": 10.3e6, "2023": 10.1e6, "2024": 10.0e6},
        },
    }
    res_06 = analyze_stock(synth, pdf_cash_debt_threshold=0.6)
    res_03 = analyze_stock(synth, pdf_cash_debt_threshold=0.3)

    m_06 = {m["key"]: m for m in res_06["metrics"]}
    m_03 = {m["key"]: m for m in res_03["metrics"]}

    # Quick ratio = (250-20)/100 = 2.3 -> fails PDF (0.5-1.0), passes Extended (>1.0)
    assert m_06["quick_ratio"]["pdf_status"] == "fail"
    assert m_06["quick_ratio"]["ext_status"] == "pass"
    assert m_06["quick_ratio"]["has_diff"] is True

    # Cash/Debt = 0.45 -> fails PDF@0.6, passes PDF@0.3, warns Extended (IC=20, ND/EBITDA=0.46)
    assert m_06["cash_to_debt"]["pdf_status"] == "fail"
    assert m_03["cash_to_debt"]["pdf_status"] == "pass"
    assert m_06["cash_to_debt"]["ext_status"] == "warn"
    assert m_06["cash_to_debt"]["has_diff"] is True

    # Book Value declining with Buybacks -> fails PDF, warns Extended
    assert m_06["book_value"]["pdf_status"] == "fail"
    assert m_06["book_value"]["ext_status"] == "warn"
    assert m_06["book_value"]["has_diff"] is True

    # Share dilution Extended-only
    assert m_06["share_dilution"]["pdf_status"] == "na"
    assert m_06["share_dilution"]["ext_status"] == "pass"
    assert m_06["share_dilution"]["has_diff"] is True
    print("  ✓ לוגיקת Diff וכל המדדים המיוחדים עברו בהצלחה.")


def _run_live_stock_check(ticker: str, mapping_entry: dict) -> dict:
    data = fetch_stock_data(ticker, mapping_sector=mapping_entry.get("sector", ""))
    cp = data["currency_profile"]
    analysis = analyze_stock(data, pdf_cash_debt_threshold=0.6)
    dcf = calculate_dcf(
        base_fcf=data["ttm"]["fcf"],
        growth_rate=0.10,
        discount_rate=0.14,
        terminal_growth_rate=0.025,
        projection_years=5,
        shares_outstanding=data["market"]["shares_outstanding"],
        cash=data["latest_bs"]["cash"] or 0.0,
        total_debt=data["latest_bs"]["total_debt"] or 0.0,
        current_price=cp["price_report_ccy"],
    )
    rev_dcf = calculate_reverse_dcf(
        current_price=cp["price_report_ccy"],
        base_fcf=data["ttm"]["fcf"],
        discount_rate=0.14,
        terminal_growth_rate=0.025,
        projection_years=5,
        shares_outstanding=data["market"]["shares_outstanding"],
        currency=cp["report_currency"],
        cash=data["latest_bs"]["cash"] or 0.0,
        total_debt=data["latest_bs"]["total_debt"] or 0.0,
    )
    sens = build_sensitivity_matrix(
        base_fcf=data["ttm"]["fcf"],
        center_growth=0.10,
        center_discount=0.14,
        terminal_growth_rate=0.025,
        projection_years=5,
        shares_outstanding=data["market"]["shares_outstanding"],
        cash=data["latest_bs"]["cash"] or 0.0,
        total_debt=data["latest_bs"]["total_debt"] or 0.0,
    )
    md = generate_markdown_report(
        stock_data=data,
        mapping_entry=mapping_entry,
        analysis=analysis,
        dcf_res=dcf,
        reverse_dcf_res=rev_dcf,
        sensitivity_df=sens,
        active_mode_label="השוואה והדגשת הבדלים",
        pdf_cash_debt_threshold=0.6,
    )
    assert len(md) > 400 and "תעודת זהות מטבעית" in md
    assert cp["price_report_ccy"] is not None and cp["price_report_ccy"] > 0
    assert cp["market_cap_report_ccy"] is not None and cp["market_cap_report_ccy"] > 0

    print(
        f"  • {ticker:8s} | מסחר: {cp['original_trading_currency']:3s} "
        f"(אג'→₪: {str(cp['price_was_agorot']):5s}) | "
        f"דוח: {cp['report_currency']:3s} | "
        f"מחיר: {format_money(cp['price_report_ccy'], cp['report_currency']):>12s} | "
        f"שווי שוק: {format_money(cp['market_cap_report_ccy'], cp['report_currency'], compact=True):>10s} | "
        f"PDF: {analysis['pdf_summary']['pass']}/{analysis['pdf_summary']['scored_total']} | "
        f"מורחב: {analysis['ext_summary']['pass']}/{analysis['ext_summary']['scored_total']} | "
        f"Diff: {analysis['diff_count']}"
    )
    return data


def test_live_stocks() -> None:
    print("[4/5] בדיקת שליפה חיה, נרמול אגורות/מטבעות, DCF וייצוא Markdown...")
    mapping = load_tase_mapping()

    eslt_entry = resolve_stock_query("ESLT", mapping)
    eslt_ta = _run_live_stock_check("ESLT.TA", eslt_entry)
    eslt_us = _run_live_stock_check("ESLT", eslt_entry)

    # אימות נרמול אגורות והתאמת שווי שוק בין ESLT.TA ל-ESLT
    assert eslt_ta["currency_profile"]["price_was_agorot"] is True, "ESLT.TA should detect Agorot (ILA)"
    assert eslt_ta["currency_profile"]["report_currency"] == eslt_us["currency_profile"]["report_currency"], (
        f"Expected same report currency for ESLT.TA and ESLT, got "
        f"{eslt_ta['currency_profile']['report_currency']} vs {eslt_us['currency_profile']['report_currency']}"
    )
    mcap_ta = eslt_ta["currency_profile"]["market_cap_report_ccy"]
    mcap_us = eslt_us["currency_profile"]["market_cap_report_ccy"]
    rel_diff = abs(mcap_ta - mcap_us) / max(mcap_us, 1.0)
    assert rel_diff < 0.15, f"ESLT.TA vs ESLT Market Cap mismatch too high: {rel_diff:.1%} ({mcap_ta:,.0f} vs {mcap_us:,.0f})"
    print(f"  ✓ עקביות דואליות ESLT.TA מול ESLT: פער שווי שוק = {rel_diff*100:.2f}% (< 15%)")

    # מניות מדווחות בשקלים (ILS)
    hlan_entry = resolve_stock_query("HLAN.TA", mapping)
    mtrx_entry = resolve_stock_query("MTRX.TA", mapping)
    hlan = _run_live_stock_check("HLAN.TA", hlan_entry)
    mtrx = _run_live_stock_check("MTRX.TA", mtrx_entry)
    assert hlan["currency_profile"]["report_currency"] == "ILS"
    assert mtrx["currency_profile"]["report_currency"] == "ILS"

    # בדיקת בנק חי (אזהרת סקטור)
    lumi_entry = resolve_stock_query("LUMI.TA", mapping)
    lumi = fetch_stock_data("LUMI.TA", mapping_sector=lumi_entry.get("sector", ""))
    assert lumi["is_unsuitable_sector"] is True
    print("  ✓ זיהוי אזהרת סקטור על LUMI.TA עבר בהצלחה.")


def test_dcf_math() -> None:
    print("[5/5] בדיקת מתמטיקה של DCF, מטריצת רגישות ו-Reverse DCF...")
    base_dcf = calculate_dcf(
        base_fcf=100e6,
        growth_rate=0.12,
        discount_rate=0.15,
        terminal_growth_rate=0.025,
        projection_years=5,
        shares_outstanding=10e6,
        cash=50e6,
        total_debt=20e6,
        current_price=120.0,
    )
    assert base_dcf["valid"] is True and base_dcf["fair_value_per_share"] > 0

    # Reverse DCF אמור לשחזר את קצב הצמיחה 12% בדיוק כאשר price == fair_value
    rev = calculate_reverse_dcf(
        current_price=base_dcf["fair_value_per_share"],
        base_fcf=100e6,
        discount_rate=0.15,
        terminal_growth_rate=0.025,
        projection_years=5,
        shares_outstanding=10e6,
        currency="ILS",
        cash=50e6,
        total_debt=20e6,
    )
    assert rev["valid"] is True
    assert abs(rev["implied_growth"] - 0.12) < 0.002, f"Expected ~0.12, got {rev['implied_growth']}"

    sens = build_sensitivity_matrix(
        base_fcf=100e6,
        center_growth=0.12,
        center_discount=0.15,
        terminal_growth_rate=0.025,
        projection_years=5,
        shares_outstanding=10e6,
        cash=50e6,
        total_debt=20e6,
    )
    assert sens.shape == (5, 5)
    print(f"  ✓ DCF & Reverse DCF עברו בדיוק גבוה (implied growth = {rev['implied_growth']*100:.2f}%).")


if __name__ == "__main__":
    test_mapping_and_upload()
    test_tooltips_and_sector_detection()
    test_diff_mode_logic()
    test_live_stocks()
    test_dcf_math()
    print("\n🎉 כל הבדיקות ב-test_engine.py עברו בהצלחה ללא שגיאות!")
