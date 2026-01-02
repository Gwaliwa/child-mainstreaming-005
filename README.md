# Child Rights Mainstreaming – Report-aligned Streamlit App

This app generates sentence-level evidence and document-level **absolute 0–4 scores** aligned to the submitted baseline report.

## Run

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Notes
- If semantic similarity fails to load (no internet / restricted DNS), the app automatically falls back to keyword-only mode.
- Adjust scoring bins, weights, thresholds, and document-type multipliers in `config.yaml`.
