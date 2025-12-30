"""
    python src/feature_engineering.py --input data/combined/combined_dataset.parquet --output-dir data/features --config config.yaml
"""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import re
import logging
from tqdm import tqdm
import yaml
import joblib

try:
    import spacy
    SPACY_AVAILABLE = True
except Exception:
    SPACY_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SBER_AVAILABLE = True
except Exception:
    SBER_AVAILABLE = False

from sklearn.decomposition import PCA

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("feature_engineering")

FUNCTION_WORDS = set([
    "the","and","of","to","in","for","on","with","at","by","from","a","is","it","that","this","as","be","are","was","were"
])

URGENCY_WORDS = set(["urgent","immediately","asap","now","today","important","attention","quick","soon"])
AUTHORITY_WORDS = set(["ceo","chief","director","manager","president","finance","accounting","executive","cfo","hr"])
MONEY_WORDS = set(["payment","invoice","wire","transfer","bank","account","funds","dollar","usd","eur","euro","amount"])

EMAIL_RE = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+', flags=re.I)
URL_RE = re.compile(r'https?://[^\s,;]+', flags=re.I)
IP_URL_RE = re.compile(r'https?://\d{1,3}(?:\.\d{1,3}){3}\b')

def safe_div(a, b):
    return float(a) / float(b) if b else 0.0

def parse_recipients(to_field):
    """
    Return list of email addresses found in 'to' field (or empty list).
    """
    if not isinstance(to_field, str) or not to_field.strip():
        return []
    found = EMAIL_RE.findall(to_field)
    if found:
        # dedupe & strip
        return list({e.strip().lower() for e in found})
    parts = re.split(r'[;,]', to_field)
    out = []
    for p in parts:
        p = p.strip()
        if '@' in p:
            out.append(p)
    return out

def get_sender_domain(from_email, from_domain_field):
    """
    Prefer explicit from_domain if available; otherwise extract from from_email.
    """
    if isinstance(from_domain_field, str) and from_domain_field:
        return from_domain_field.lower()
    if isinstance(from_email, str) and '@' in from_email:
        return from_email.split('@')[-1].lower()
    return ""

def extract_urls(text):
    if not isinstance(text, str) or not text:
        return []
    return URL_RE.findall(text)

def count_unique_url_domains(urls):
    domains = set()
    for u in urls:
        try:
            dom = re.sub(r'^https?://', '', u).split('/')[0].split(':')[0].lower()
            domains.add(dom)
        except Exception:
            continue
    return len(domains)

def mask_pii(text):
    if not isinstance(text, str) or not text:
        return ""
    t = EMAIL_RE.sub("<EMAIL>", text)
    t = re.sub(r'(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}', '<PHONE>', t)
    return t

def compute_stylometry(text, nlp=None):
    if not isinstance(text, str) or not text.strip():
        return {
            "num_tokens": 0, "num_sentences": 0, "avg_sent_len": 0.0,
            "type_token_ratio": 0.0, "func_word_ratio": 0.0,
            "punct_ratio": 0.0, "upper_ratio": 0.0,
            "urgency_ratio": 0.0, "auth_ratio": 0.0, "money_ratio": 0.0
        }

    if nlp is not None:
        doc = nlp(text)
        tokens = [t.text for t in doc if not t.is_space]
        num_tokens = len(tokens)
        sents = list(doc.sents)
        num_sentences = len(sents) if sents else 1
        avg_sent_len = safe_div(num_tokens, num_sentences)
        lower_tokens = [t.lower() for t in tokens]
    else:
        tokens = re.findall(r"\w+|\S", text)
        num_tokens = len([t for t in tokens if re.match(r'\w+', t)])
        sents = re.split(r'[.!?]+', text)
        num_sentences = len([s for s in sents if s.strip()]) or 1
        avg_sent_len = safe_div(num_tokens, num_sentences)
        lower_tokens = [t.lower() for t in tokens if re.match(r'\w+', t)]

    type_token_ratio = safe_div(len(set(lower_tokens)), max(1, len(lower_tokens)))
    func_word_ratio = safe_div(sum(1 for t in lower_tokens if t in FUNCTION_WORDS), max(1, len(lower_tokens)))
    punct_ratio = safe_div(sum(1 for c in text if c in "!?.,;:"), max(1, len(text)))
    upper_ratio = safe_div(sum(1 for c in text if c.isupper()), max(1, len(text)))

    urgency_ratio = safe_div(sum(1 for t in lower_tokens if t in URGENCY_WORDS), max(1, len(lower_tokens)))
    auth_ratio = safe_div(sum(1 for t in lower_tokens if t in AUTHORITY_WORDS), max(1, len(lower_tokens)))
    money_ratio = safe_div(sum(1 for t in lower_tokens if t in MONEY_WORDS), max(1, len(lower_tokens)))

    return {
        "num_tokens": num_tokens,
        "num_sentences": num_sentences,
        "avg_sent_len": avg_sent_len,
        "type_token_ratio": type_token_ratio,
        "func_word_ratio": func_word_ratio,
        "punct_ratio": punct_ratio,
        "upper_ratio": upper_ratio,
        "urgency_ratio": urgency_ratio,
        "auth_ratio": auth_ratio,
        "money_ratio": money_ratio
    }

def main(args):
    cfg = {}
    if args.config:
        with open(args.config, "r") as fh:
            cfg = yaml.safe_load(fh)
    seed = cfg.get("seed", 42)
    np.random.seed(seed)

    input_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_embeddings = args.use_embeddings or cfg.get("use_embeddings", False)
    emb_model_name = args.embedding_model or cfg.get("embedding_model", "all-MiniLM-L6-v2")
    pca_dims = args.pca_dims or cfg.get("pca_dims", 30)

    nlp = None
    if SPACY_AVAILABLE:
        try:
            nlp = spacy.load("en_core_web_sm", disable=["ner"])
            logger.info("Loaded spaCy en_core_web_sm")
        except Exception as e:
            logger.warning("Failed to load spaCy model: %s. Falling back to simple tokenization.", e)
            nlp = None
    else:
        logger.info("spaCy not available; using simple tokenization.")

    logger.info("Reading input: %s", input_path)
    if input_path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path, dtype=str, low_memory=False)

    logger.info("Input rows: %d", len(df))

    def col(x): return x if x in df.columns else None

    if 'body_masked' not in df.columns:
        if 'body' in df.columns:
            df['body_masked'] = df['body'].apply(mask_pii)
        else:
            df['body_masked'] = ""

    if 'from_email' not in df.columns:
        df['from_email'] = df.get('from', "").astype(str).str.extract(r'([\w\.-]+@[\w\.-]+\.\w+)', expand=False).fillna("")

    if 'from_domain' not in df.columns:
        df['from_domain'] = df['from_email'].str.split('@').str[-1].fillna("")

    if 'to' not in df.columns:
        df['to'] = df.get('to_emails', "").astype(str)

    emb_texts = []  # keep order to reattach later
    emb_indices = []  # map to row index

    rows_out = []
    logger.info("Extracting features for %d rows...", len(df))

    for idx, r in tqdm(df.iterrows(), total=len(df), desc="rows"):
        message_id = r.get("message_id", "") or f"idx-{idx}"
        label = r.get("label", "")
        source = r.get("source", "")
        from_email = str(r.get("from_email", "") or "")
        from_domain = get_sender_domain(from_email, r.get("from_domain", ""))
        to_field = str(r.get("to", "") or "")
        to_emails = parse_recipients(to_field)
        num_recipients = len(to_emails) if to_emails else 1
        sender_domain_mismatch = 0
        if len(to_emails) > 0 and from_domain:
            rec_domains = {e.split('@')[-1].lower() for e in to_emails if '@' in e}
            if rec_domains and any(d != from_domain for d in rec_domains):
                sender_domain_mismatch = 1
        date_iso = r.get("date_iso", "")
        hour_of_day = -1
        is_weekend = -1
        if isinstance(date_iso, str) and date_iso:
            try:
                ts = pd.to_datetime(date_iso, errors="coerce")
                if not pd.isna(ts):
                    hour_of_day = int(ts.hour)
                    is_weekend = int(ts.weekday() >= 5)
            except Exception:
                pass

        subject = str(r.get("subject", "") or "")
        subject_len = len(subject)
        subject_lower = subject.lower()
        subject_contains_reply_fw = int(bool(re.search(r'\b(re:|fw:|fwd:)\b', subject_lower, flags=re.I)))
        subject_contains_money = int(bool(re.search(r'\b(invoice|payment|amount|bank|wire|transfer)\b', subject_lower, flags=re.I)))

        body_masked = str(r.get("body_masked", "") or "")
        body_text_for_stylo = body_masked if body_masked else str(r.get("body", "") or "")

        # safety check
        MAX_STYLO_CHARS = 100000  # conservative, safe

        def safe_body_for_stylometry(text):
            if not isinstance(text, str):
                return ""
            if len(text) > MAX_STYLO_CHARS:
                return text[:MAX_STYLO_CHARS]
            return text

        safe_text = safe_body_for_stylometry(body_text_for_stylo)
        styl = compute_stylometry(safe_text, nlp=nlp)

        urls = []
        if 'urls' in df.columns:
            pre_urls = r.get("urls", "")
            if isinstance(pre_urls, str) and pre_urls.strip():
                urls = [u for u in pre_urls.split(';') if u.strip()]
        if not urls:
            urls = extract_urls(body_text_for_stylo)
        has_urls = int(len(urls) > 0)
        num_urls = len(urls)
        url_unique_domains = count_unique_url_domains(urls)
        has_ip_url = int(bool(any(IP_URL_RE.search(u) for u in urls)))

        same_domain_reply = -1
        in_reply_to = r.get("in_reply_to", "") or r.get("references", "") or ""
        if isinstance(in_reply_to, str) and in_reply_to:
            m = EMAIL_RE.search(in_reply_to)
            if m:
                in_domain = m.group(0).split('@')[-1].lower()
                same_domain_reply = int(in_domain == from_domain)
            else:
                same_domain_reply = 0

        sender_domain_freq = np.nan

        if use_embeddings:
            emb_texts.append(body_text_for_stylo)
            emb_indices.append(idx)

        row_out = {
            "message_id": message_id,
            "label": int(r.get("label")) if pd.notna(r.get("label")) and str(r.get("label")).strip().isdigit() else r.get("label"),
            "source": source,
            "from_email": from_email,
            "from_domain": from_domain,
            "to_field": to_field,
            "num_recipients": num_recipients,
            "sender_domain_mismatch": sender_domain_mismatch,
            "date_iso": date_iso,
            "hour_of_day": hour_of_day,
            "is_weekend": is_weekend,
            "subject_len": subject_len,
            "subject_contains_reply_fw": subject_contains_reply_fw,
            "subject_contains_money": subject_contains_money,
            **styl,
            "has_urls": has_urls,
            "num_urls": num_urls,
            "url_unique_domains": url_unique_domains,
            "has_ip_url": has_ip_url,
            "same_domain_reply": same_domain_reply,
            # placeholders
            "sender_domain_freq": sender_domain_freq,
            "body_text": body_text_for_stylo
        }
        rows_out.append(row_out)

    feat_df = pd.DataFrame(rows_out)
    logger.info("Computed base features for %d rows", len(feat_df))

    if 'from_domain' in df.columns:
        domain_series = df.get('from_domain', pd.Series([""]*len(df))).fillna("")
        domain_counts = domain_series.value_counts().to_dict()
        if 'from_domain' in feat_df.columns:
            feat_df['sender_domain_freq'] = feat_df['from_domain'].map(domain_counts).fillna(0).astype(int)
        else:
            feat_df['sender_domain_freq'] = [domain_counts.get(d, 0) for d in domain_series.fillna("")[:len(feat_df)]]

    # optional embeddings
    if use_embeddings:
        if not SBER_AVAILABLE:
            logger.error("sentence-transformers not installed; cannot compute embeddings. Re-run without --use-embeddings or install sentence-transformers.")
            raise RuntimeError("Embeddings requested but sentence-transformers unavailable.")
        logger.info("Computing embeddings with model: %s", emb_model_name)
        model = SentenceTransformer(emb_model_name)
        batch_size = 64
        embs = []
        for i in tqdm(range(0, len(emb_texts), batch_size), desc="emb batches"):
            batch = emb_texts[i:i+batch_size]
            emb = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
            embs.append(emb)
        embs = np.vstack(embs)
        logger.info("Fitting PCA to reduce to %d dims", pca_dims)
        pca = PCA(n_components=min(pca_dims, embs.shape[1]), random_state=seed)
        embs_reduced = pca.fit_transform(embs)
        emb_cols = [f"emb_{i}" for i in range(embs_reduced.shape[1])]
        emb_df = pd.DataFrame(np.zeros((len(feat_df), embs_reduced.shape[1])), columns=emb_cols)
        for i_row, emb_row in enumerate(embs_reduced):
            if i_row < len(emb_df):
                emb_df.iloc[i_row] = emb_row
        feat_df = pd.concat([feat_df.reset_index(drop=True), emb_df.reset_index(drop=True)], axis=1)
        joblib.dump(pca, out_dir / "pca.joblib")
        logger.info("Saved PCA to %s", out_dir / "pca.joblib")

    if args.keep_body:
        feat_df.to_parquet(Path(args.output_dir) / "features_with_body.parquet", index=False, compression="snappy")
    feat_df = feat_df.drop(columns=["body_text"], errors='ignore')

    out_path = Path(args.output_dir) / "features.parquet"
    feat_df.to_parquet(out_path, index=False, compression="snappy")
    feat_df.to_csv(Path(args.output_dir) / "features.csv", index=False)
    logger.info("Wrote features to %s (rows=%d)", out_path, len(feat_df))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to combined dataset (parquet or csv)")
    p.add_argument("--output-dir", default="data/features", help="Directory for features output")
    p.add_argument("--config", default="config.yaml", help="Optional YAML config file")
    p.add_argument("--use-embeddings", action="store_true", help="Compute SBERT embeddings + PCA (slow)")
    p.add_argument("--embedding-model", default="all-MiniLM-L6-v2", help="SentenceTransformer model name")
    p.add_argument("--pca-dims", type=int, default=30, help="PCA dims for embedding reduction")
    p.add_argument("--keep-body", action="store_true", help="Save intermediate features_with_body.parquet (contains masked body) for debugging")
    args = p.parse_args()
    main(args)
