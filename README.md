# TASE Value Analyzer 📊

אפליקציית ווב ב-Python + Streamlit בעברית מלאה (RTL) לניתוח השקעות ערך במניות **בורסת תל אביב (TASE)** ומניות ישראליות דואליות, מוכנה לפריסה חינמית ב-Streamlit Community Cloud.

## מה כוללת האפליקציה?
- **נרמול אגורות ומטבעות אוטומטי:** זיהוי אגורות (`ILA` → `₪`), שליפת שער `USD/ILS` עדכני מ-`yfinance` (עם fallback בטוח), ותעודת זהות מטבעית שקופה בראש הדוח.
- **חיפוש חכם בארבעה אופנים:** מספר נייר ערך בבורסה (`security_id`), שם חברה בעברית, סימול ת"א (`.TA`), או סימול דואלי בארה"ב — כולל מתג בחירה למניות דואליות והעלאת קובץ CSV/Excel מעודכן בזמן ריצה.
- **שני מצבי חישוב + הדגשת הבדלים (Diff Mode):** השוואה צמודה בין **צ'ק-ליסט מקורי (PDF)** לבין **מצב מורחב / מותאם** (כולל סף Cash/Debt בר-בחירה `0.6` / `0.3`, Interest Coverage, Net Debt/EBITDA, Quick Ratio `0.5–1.0` מול `> 1.0`, דגל לבדיקה ל-Book Value עם Buybacks/דיבידנדים, ודילול מניות שנתי).
- **הערכת שווי אינטראקטיבית:** בדיקת `10 × FCF` מול שווי שוק, מחשבון **DCF** עם סליידרים, **מטריצת רגישות (Heatmap)**, ו-**Reverse DCF** אוטומטי (Bisection).
- **חוויית משתמש:** ממשק עברית RTL מלא (מספרים/מטבעות/אחוזים מוגנים ב-LTR), Tooltips מפורטים במעבר עכבר (`ⓘ`), גרפים אינטראקטיביים ב-Plotly, זיהוי ואזהרה אוטומטיים לבנקים/ביטוח/נדל"ן/REIT, וקישורים ישירים לאתר הבורסה ולמאיה.
- **ייצוא למחקר:** כפתור להורדת דוח Markdown נקי בעברית המוכן להעלאה ל-NotebookLM או הדבקה ב-Gemini.

## מבנה הפרויקט

| קובץ | תפקיד |
| :--- | :--- |
| `app.py` | ממשק המשתמש המרכזי ב-Streamlit (RTL, Tooltips, Plotly, DCF) |
| `data_engine.py` | שליפת נתונים מ-`yfinance` עם cache, נרמול אגורות/מטבעות וזיהוי סקטור |
| `analyzer.py` | מנוע מדדים בשני מצבים, Diff Engine, DCF, מטריצת רגישות ו-Reverse DCF |
| `tooltips.py` | מילון מושגים מלא בעברית ורכיב Hover Tooltip |
| `tase_mapping.json` | מיפוי מובנה של מניות ת"א טכנולוגיה, תעשייה ודואליות |
| `exporter.py` | מחולל דוחות Markdown למחקר |
| `test_engine.py` | סקריפט בדיקות אוטומטי (מיפוי, נרמול מטבעות, Diff, DCF, שליפה חיה) |
| `requirements.txt` | תלויות מינימליות: `streamlit`, `yfinance`, `pandas`, `numpy`, `plotly` |
| `.streamlit/config.toml` | הגדרות עיצוב והפעלה |

## הרצה מקומית

```bash
pip install -r requirements.txt
streamlit run app.py
```

להרצת בדיקות המנוע:

```bash
python test_engine.py
```

## פריסה ב-Streamlit Community Cloud

1. היכנס ל-[share.streamlit.io](https://share.streamlit.io/) והתחבר עם חשבון GitHub.
2. לחץ על **Create app** → **Deploy a public app from GitHub**.
3. בחר את המאגר (`tase-value-analyzer`), ענף `main`, וקובץ ראשי: `app.py`.
4. לחץ על **Deploy!** — האפליקציה תעלה לכתובת חינמית `*.streamlit.app`.

---
*הנתונים נשלפים מ-Yahoo Finance ומיועדים למחקר ולמידה בלבד. אין לראות בתוצאות ייעוץ השקעות.*
