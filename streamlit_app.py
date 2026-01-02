
import io
import json
import math
import re
import traceback
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import yaml
from pathlib import Path


# Optional semantic dependency
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


# ---------------- Config / Resources ----------------

DEFAULT_CFG = {
    "similarity_threshold": 0.55,
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "offline_mode": False,
    "model_local_path": "",

    # Evidence weights (sentence-level)
    "weights": {
        "generic": 0.20,
        "operational": 0.25,
        "institutional": 0.30
    },

    # Document-type multipliers (as per submitted report)
    "doc_type_multiplier": {
        "Policy": 0.8,
        "CPD": 0.6,
        "COAR": 1.0
    },

    # Absolute 0–4 mapping bins over ADJUSTED RAW SCORE
    # Format: [low_inclusive, high_inclusive, score]
    "absolute_score_bins": [
        [0.0, 0.0, 0],
        [1e-12, 0.60, 1],
        [0.60, 1.50, 2],
        [1.50, 3.00, 3],
        [3.00, None, 4]
    ],

    "min_sentence_chars": 20,

    # Simple heuristic markers for “institutional/mechanism” signals
    "institutional_markers": [
        "accountability", "grievance", "complaint", "ombudsman", "oversight",
        "safeguard", "do no harm", "risk management", "monitoring system",
        "data system", "m&e system", "governance", "coordination mechanism",
        "standard operating", "protocol", "guideline", "policy framework",
        "capacity building", "institutional capacity", "budget", "resource allocation"
    ],
}

SENT_SPLIT_RE = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z0-9])")


def load_cfg() -> Dict:
    # Look for config.yaml in same folder if running from repo/package
    cfg = dict(DEFAULT_CFG)
    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        # shallow merge + nested merges we care about
        cfg.update({k: v for k, v in user_cfg.items() if k not in ("weights", "doc_type_multiplier")})
        if "weights" in user_cfg:
            cfg["weights"].update(user_cfg["weights"] or {})
        if "doc_type_multiplier" in user_cfg:
            cfg["doc_type_multiplier"].update(user_cfg["doc_type_multiplier"] or {})
        if "absolute_score_bins" in user_cfg:
            cfg["absolute_score_bins"] = user_cfg["absolute_score_bins"]
    except Exception:
        pass
    return cfg


def load_dimensions_keywords() -> Dict[str, List[str]]:
    # default file name used in your packages
    with open("dimensions_keywords.json", "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def split_sentences(text: str, min_len: int) -> List[str]:
    parts = SENT_SPLIT_RE.split(normalize_text(text))
    return [p for p in parts if len(p) >= min_len]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


@st.cache_resource(show_spinner=False)
def _load_model_cached(model_name: str, local_path: str, offline_mode: bool):
    """
    Offline-safe model loader:
    - If offline_mode is True or local_path is provided, attempts local load only.
    - If internet/model download fails, raises (handled upstream).
    """
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers not installed.")

    if local_path:
        return SentenceTransformer(local_path)

    if offline_mode:
        # Force local cache only (will fail if not cached locally)
        return SentenceTransformer(model_name, local_files_only=True)

    # Normal behaviour (may download on first run)
    return SentenceTransformer(model_name)


def try_load_model(cfg: Dict) -> Tuple[Optional[object], Optional[str]]:
    if SentenceTransformer is None:
        return None, "Semantic model unavailable: sentence-transformers is not installed."
    try:
        m = _load_model_cached(cfg["model_name"], cfg.get("model_local_path", ""), bool(cfg.get("offline_mode", False)))
        return m, None
    except Exception as e:
        return None, f"Semantic model could not be loaded ({type(e).__name__}: {e}). Running keyword-only mode."


def embed_sentences(model, sentences: List[str]) -> np.ndarray:
    return np.asarray(model.encode(sentences, show_progress_bar=False, normalize_embeddings=True))


def build_dimension_embeddings(model, dims: Dict[str, List[str]]) -> Dict[str, np.ndarray]:
    dim_texts = {d: " ".join(kws) for d, kws in dims.items()}
    dim_names = list(dim_texts.keys())
    emb = embed_sentences(model, [dim_texts[d] for d in dim_names])
    return {d: emb[i] for i, d in enumerate(dim_names)}


def keyword_hit(sentence: str, keywords: List[str]) -> bool:
    s = sentence.lower()
    return any(k.lower() in s for k in keywords)


def classify_sentence(sentence: str, cfg: Dict) -> str:
    """
    Lightweight heuristic for weight tier assignment.
    """
    s = sentence.lower()
    inst = any(m in s for m in cfg.get("institutional_markers", []))
    if inst:
        return "institutional"
    # operational cues (verbs/process words)
    operational_markers = ["implement", "deliver", "provide", "ensure", "strengthen", "train", "support", "monitor", "report", "establish", "develop"]
    if any(m in s for m in operational_markers):
        return "operational"
    return "generic"


def map_absolute_score(x: float, bins: List[List]) -> int:
    """
    Maps adjusted raw score to an ABSOLUTE 0–4 score (maturity-style),
    consistent with the submitted report.
    """
    try:
        val = float(x)
    except Exception:
        return 0

    for low, high, score in bins:
        low = float(low)
        high_val = float("inf") if high is None else float(high)
        # inclusive bounds
        if low <= val <= high_val:
            return int(score)
    return 0


@dataclass
class EvidenceRow:
    doc_type: str
    doc_name: str
    dimension: str
    sentence: str
    match_type: str
    similarity: float
    weight: float


def process_documents(
    df: pd.DataFrame,
    doc_type: str,
    name_col: str,
    text_col: str,
    dims: Dict[str, List[str]],
    cfg: Dict,
    use_semantic: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
    - evidence_df: sentence-level evidence with weights, similarity, match_type
    - scores_df: document-level scores per dimension with RawWeight, adjusted_raw_score, final_score (ABSOLUTE 0–4)
    """
    evidence: List[EvidenceRow] = []

    model = None
    dim_emb = None
    semantic_enabled = bool(use_semantic)
    if semantic_enabled:
        model, err = try_load_model(cfg)
        if err:
            st.warning(err)
            semantic_enabled = False
        else:
            dim_emb = build_dimension_embeddings(model, dims)

    sim_thr = float(cfg["similarity_threshold"])
    weights = cfg["weights"]
    min_len = int(cfg.get("min_sentence_chars", 20))
    mult = cfg["doc_type_multiplier"].get(doc_type, 1.0)
    bins = cfg["absolute_score_bins"]

    for _, row in df.iterrows():
        doc_name = str(row.get(name_col, "")).strip()
        text = str(row.get(text_col, "")).strip()
        if not doc_name or not text:
            continue

        sents = split_sentences(text, min_len=min_len)
        if not sents:
            continue

        sent_emb = None
        if semantic_enabled and model is not None:
            sent_emb = embed_sentences(model, sents)

        for i, s in enumerate(sents):
            # 1) Keyword hit
            for d, kws in dims.items():
                if keyword_hit(s, kws):
                    tier = classify_sentence(s, cfg)
                    w = float(weights.get(tier, weights["generic"]))
                    evidence.append(EvidenceRow(doc_type, doc_name, d, s, "keyword", 1.0, w))
                    continue

                # 2) Semantic hit
                if semantic_enabled and sent_emb is not None and dim_emb is not None:
                    sim = cosine_sim(sent_emb[i], dim_emb[d])
                    if sim >= sim_thr:
                        tier = classify_sentence(s, cfg)
                        w = float(weights.get(tier, weights["generic"]))
                        evidence.append(EvidenceRow(doc_type, doc_name, d, s, "semantic", float(sim), w))

    if not evidence:
        # Empty outputs
        evidence_df = pd.DataFrame(columns=["doc_type","doc_name","dimension","sentence","match_type","similarity","weight"])
        scores_df = pd.DataFrame(columns=["doc_type","doc_name","dimension","RawWeight","adjusted_raw_score","final_score"])
        return evidence_df, scores_df

    evidence_df = pd.DataFrame([e.__dict__ for e in evidence])

    # Aggregate to raw + adjusted + ABSOLUTE 0-4
    scores_df = (
        evidence_df.groupby(["doc_type", "doc_name", "dimension"], as_index=False)["weight"]
        .sum()
        .rename(columns={"weight": "RawWeight"})
    )
    scores_df["adjusted_raw_score"] = scores_df["RawWeight"].astype(float) * float(mult)
    scores_df["final_score"] = scores_df["adjusted_raw_score"].apply(lambda v: map_absolute_score(v, bins)).astype(int)

    return evidence_df, scores_df


# ---------------- UI ----------------

st.set_page_config(page_title="Child Rights Mainstreaming – CSV Generator", layout="wide")
st.title("Child Rights Mainstreaming – CSV Generator ")

cfg = load_cfg()

st.info(
    "This app is using **absolute 0–4 scoring** (maturity-style) "
    "based on fixed thresholds over the adjusted raw evidence score (after document-type multipliers). "
    "It does **not** use relative min–max normalisation."
)

with st.expander("Scoring parameters (as implemented)"):
    st.write("Document-type multipliers:", cfg["doc_type_multiplier"])
    st.write("Semantic similarity threshold:", cfg["similarity_threshold"])
    st.write("Sentence weights:", cfg["weights"])
    st.write("Absolute score bins (adjusted raw score → 0–4):", cfg["absolute_score_bins"])

dims = load_dimensions_keywords()

st.sidebar.header("Inputs")

uploaded = st.sidebar.file_uploader("Upload CPD/COAR/Policy file (CSV or Excel)", type=["csv", "xlsx"], accept_multiple_files=True)

use_semantic = st.sidebar.checkbox("Enable semantic similarity (requires model)", value=True)

if not uploaded:
    st.stop()

def read_any(file):
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)

all_outputs = []

for f in uploaded:
    df = read_any(f)
    st.subheader(f"File: {f.name}")
    st.write("Preview", df.head(5))

    cols = list(df.columns)
    # Guess columns
    name_guess = 0
    text_guess = 1 if len(cols) > 1 else 0
    for c in cols:
        if str(c).lower() in ("filename", "doc_name", "document", "docid", "id"):
            name_guess = cols.index(c); break
    for c in cols:
        if str(c).lower() in ("content", "text", "extracted_text", "body", "context"):
            text_guess = cols.index(c); break

    doc_type = st.selectbox("Document type", ["Policy","CPD","COAR"], key=f"doctype_{f.name}")
    name_col = st.selectbox("Document name/id column", cols, index=name_guess, key=f"name_{f.name}")
    text_col = st.selectbox("Text/content column", cols, index=text_guess, key=f"text_{f.name}")

    if st.button(f"Run analysis for {f.name}", key=f"run_{f.name}"):
        try:
            ev, sc = process_documents(df, doc_type, name_col, text_col, dims, cfg, use_semantic=use_semantic)
            st.success(f"Completed: {f.name}")

            st.write("Scores (per document × dimension)", sc.head(20))
            st.write("Evidence sentences (sample)", ev.head(20))

            # Save for downloads
            all_outputs.append((f.name, doc_type, ev, sc))
        except Exception as e:
            st.error(f"Failed: {type(e).__name__}: {e}")
            st.code(traceback.format_exc())

if not all_outputs:
    st.stop()

# Build downloadable bundle
zip_buf = io.BytesIO()
with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
    for fname, dtype, ev, sc in all_outputs:
        base = re.sub(r"[^A-Za-z0-9_\-]+", "_", Path(fname).stem)
        ev_name = f"all_evidence_sentences_{base}_{dtype}.csv"
        sc_name = f"all_scores_{base}_{dtype}.csv"
        z.writestr(ev_name, ev.to_csv(index=False))
        z.writestr(sc_name, sc.to_csv(index=False))

zip_buf.seek(0)
st.download_button("Download ALL outputs (ZIP)", data=zip_buf.getvalue(), file_name="child_rights_mainstreaming_outputs.zip", mime="application/zip")

