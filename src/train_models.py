#!/usr/bin/env python3
"""
 python src/train_models.py --input data/features/features.parquet --output-dir results --config config.yaml --per-sender --time-split
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import yaml
import joblib
import logging
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, confusion_matrix, classification_report
from sklearn.metrics.pairwise import euclidean_distances

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_models")

def load_config(path):
    default = {
        "seed": 42,
        "rf": {"n_estimators": 200, "max_depth": 12},
        "test_size": 0.20
    }
    if path and Path(path).exists():
        cfg = yaml.safe_load(open(path))
        default.update(cfg)
    return default

def identify_feature_sets(df):
    cols = list(df.columns)
    stylometry_keywords = ["avg_sent_len", "num_tokens", "num_sentences", "type_token_ratio",
                           "func_word_ratio", "punct_ratio", "upper_ratio",
                           "urgency_ratio", "auth_ratio", "money_ratio"]
    stylometry_cols = [c for c in cols if any(c.startswith(s) or c == s for s in stylometry_keywords) or c.startswith("emb_")]
    metadata_keywords = ["sender_domain_freq", "hour_of_day", "is_weekend", "subject_len",
                         "sender_domain_mismatch", "num_recipients", "has_urls", "num_urls",
                         "url_unique_domains", "has_ip_url", "same_domain_reply",
                         "subject_contains_reply_fw", "subject_contains_money"]
    metadata_cols = [c for c in cols if c in metadata_keywords]
    logger.info("Identified %d stylometry cols and %d metadata cols", len(stylometry_cols), len(metadata_cols))
    logger.info("Stylometry sample cols: %s", stylometry_cols[:10])
    logger.info("Metadata cols: %s", metadata_cols)
    return stylometry_cols, metadata_cols

def ensure_label_numeric(df, label_col="label"):
    if label_col not in df.columns:
        raise ValueError("Label column 'label' not found in features.")
    if df[label_col].dtype == object:
        df[label_col] = df[label_col].astype(str).str.strip().str.lower()
        df[label_col] = df[label_col].map({"spam":1,"phish":1,"phishing":1,"malicious":1,"1":1,"0":0,"ham":0,"legitimate":0,"legit":0}).astype(float)
    df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
    df = df[df[label_col].notna()]
    df[label_col] = df[label_col].astype(int)
    return df

def compute_sender_style_distance(df, stylometry_cols, sender_col="from_email", min_history=5):
    
    df = df.copy()
    df["sender_style_distance"] = np.nan
    return df

def build_sender_profiles(train_df, stylometry_cols, sender_col="from_email", min_history=5):
    
    profiles = {}
    counts = {}
    # keep only rows with sender_col non-empty and stylometry data present
    tmp = train_df[[sender_col] + stylometry_cols].copy()
    tmp = tmp[tmp[sender_col].notna() & (tmp[sender_col] != "")]
    grouped = tmp.groupby(sender_col)
    for sender, g in grouped:
        if len(g) >= min_history:
            # centroid of stylometry features (fillna with 0)
            mat = g[stylometry_cols].fillna(0).values.astype(float)
            centroid = np.mean(mat, axis=0)
            profiles[sender] = centroid
            counts[sender] = len(g)
    logger.info("Built %d sender profiles (min_history=%d)", len(profiles), min_history)
    return profiles, counts

def attach_sender_distance(df, profiles, stylometry_cols, sender_col="from_email", default_dist=None):
    
    out = []
    for idx, row in df.iterrows():
        sender = row.get(sender_col, "")
        vec = row[stylometry_cols].fillna(0).astype(float).values.reshape(1, -1)
        if sender in profiles:
            centroid = profiles[sender].reshape(1, -1)
            d = euclidean_distances(vec, centroid)[0,0]
            out.append(float(d))
        else:
            out.append(default_dist if default_dist is not None else np.nan)
    return np.array(out, dtype=float)

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    try:
        probs = model.predict_proba(X_test)[:,1]
    except Exception:
        try:
            probs = model.decision_function(X_test)
        except Exception:
            probs = None
    p, r, f, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
    auc = roc_auc_score(y_test, probs) if (probs is not None and len(np.unique(y_test))==2) else np.nan
    return {"precision":float(p), "recall":float(r), "f1":float(f), "roc_auc":float(auc)}

def main(args):
    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    np.random.seed(seed)

    input_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading features from %s", input_path)
    if input_path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path, low_memory=False)

    df = ensure_label_numeric(df, label_col="label")

    stylometry_cols, metadata_cols = identify_feature_sets(df)

    if not metadata_cols:
        possible_meta = ["sender_domain_freq","hour_of_day","is_weekend","subject_len","num_recipients","has_urls","num_urls"]
        metadata_cols = [c for c in possible_meta if c in df.columns]

    if args.per_sender:
        # compute placeholder column and later fill after training split
        df = compute_sender_style_distance(df, stylometry_cols, sender_col=args.sender_col, min_history=args.min_sender_history)

    if args.time_split:
        if "date_iso" not in df.columns:
            raise ValueError("Time split requested but no 'date_iso' column found in features.")
        df['date_parsed'] = pd.to_datetime(df['date_iso'], errors='coerce')
        cutoff = df['date_parsed'].quantile(1.0 - cfg.get("test_size", 0.2))
        logger.info("Temporal split cutoff date: %s", str(cutoff))
        train_df = df[df['date_parsed'] <= cutoff].copy()
        test_df = df[df['date_parsed'] > cutoff].copy()
        if len(train_df) < 100 or len(test_df) < 100:
            logger.warning("Temporal split created too small train/test. Falling back to random stratified split.")
            train_df, test_df = train_test_split(df, test_size=cfg.get("test_size", 0.2), stratify=df['label'], random_state=seed)
    else:
        train_df, test_df = train_test_split(df, test_size=cfg.get("test_size", 0.2), stratify=df['label'], random_state=seed)

    logger.info("Train rows: %d, Test rows: %d", len(train_df), len(test_df))

    if args.per_sender:
        profiles, counts = build_sender_profiles(train_df, stylometry_cols, sender_col=args.sender_col, min_history=args.min_sender_history)
        train_known_mask = train_df[args.sender_col].isin(profiles.keys())
        if train_known_mask.any():
            train_known = train_df[train_known_mask]
            train_known_vecs = train_known[stylometry_cols].fillna(0).values.astype(float)
            centroid_map = {s:profiles[s] for s in profiles}
            dlist = []
            for idx, row in train_known.iterrows():
                sender = row[args.sender_col]
                centroid = centroid_map.get(sender)
                if centroid is None:
                    dlist.append(np.nan)
                else:
                    vec = row[stylometry_cols].fillna(0).values.reshape(1, -1)
                    d = euclidean_distances(vec, centroid.reshape(1,-1))[0,0]
                    dlist.append(float(d))
            default_dist = float(np.nanmean(dlist))
        else:
            default_dist = np.nan

        logger.info("Default sender distance (used for unknown senders): %s", str(default_dist))

        train_dist = attach_sender_distance(train_df, profiles, stylometry_cols, sender_col=args.sender_col, default_dist=default_dist)
        test_dist = attach_sender_distance(test_df, profiles, stylometry_cols, sender_col=args.sender_col, default_dist=default_dist)
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        train_df['sender_style_distance'] = train_dist
        test_df['sender_style_distance'] = test_dist
        if 'sender_style_distance' not in metadata_cols:
            metadata_cols.append('sender_style_distance')

    feature_sets = {
        "metadata": [c for c in metadata_cols if c in df.columns],
        "stylometry": [c for c in stylometry_cols if c in df.columns],
    }
    feature_sets["combined"] = list(set(feature_sets["metadata"] + feature_sets["stylometry"]))

    for k in list(feature_sets.keys()):
        if not feature_sets[k]:
            logger.warning("Feature set '%s' is empty and will be skipped.", k)
            feature_sets.pop(k)

    rf_params = cfg.get("rf", {})
    rf = RandomForestClassifier(n_estimators=rf_params.get("n_estimators", 200),
                                max_depth=rf_params.get("max_depth", 12),
                                random_state=seed, n_jobs=-1)
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))])

    experiments = []

    for feat_name, cols in feature_sets.items():
        if not cols:
            continue
        logger.info("Running experiments for feature set '%s' with %d columns.", feat_name, len(cols))

        X_train = train_df[cols].fillna(0).values
        y_train = train_df['label'].values
        X_test = test_df[cols].fillna(0).values
        y_test = test_df['label'].values

        logger.info("Training Logistic Regression on %s", feat_name)
        lr.fit(X_train, y_train)
        res_lr = evaluate_model(lr, X_test, y_test)
        res_lr.update({"model":"LogisticRegression", "feature_set": feat_name, "n_train": len(train_df), "n_test": len(test_df)})
        experiments.append(res_lr)
        joblib.dump({"model": lr, "cols": cols, "type":"LogisticRegression"}, out_dir / f"lr_{feat_name}.joblib")

        logger.info("Training Random Forest on %s", feat_name)
        rf.fit(X_train, y_train)
        res_rf = evaluate_model(rf, X_test, y_test)
        res_rf.update({"model":"RandomForest", "feature_set": feat_name, "n_train": len(train_df), "n_test": len(test_df)})
        experiments.append(res_rf)
        joblib.dump({"model": rf, "cols": cols, "type":"RandomForest"}, out_dir / f"rf_{feat_name}.joblib")

    exp_df = pd.DataFrame(experiments)
    exp_df = exp_df[["model","feature_set","precision","recall","f1","roc_auc","n_train","n_test"]]
    exp_df.to_csv(out_dir / "experiments.csv", index=False)
    logger.info("Saved experiments summary to %s", out_dir / "experiments.csv")

    best_row = exp_df.sort_values("f1", ascending=False).iloc[0]
    logger.info("Best experiment: %s", best_row.to_dict())

    best_model_name = best_row['model']
    best_feat_set = best_row['feature_set']
    artifact_path = out_dir / (f"rf_{best_feat_set}.joblib" if best_model_name == "RandomForest" else f"lr_{best_feat_set}.joblib")
    if artifact_path.exists():
        artifact = joblib.load(artifact_path)
        joblib.dump(artifact, out_dir / "best_model.joblib")
        logger.info("Saved best model artifact to %s", out_dir / "best_model.joblib")
    else:
        logger.warning("Artifact for best experiment not found at %s", artifact_path)

    train_df.to_parquet(out_dir / "train_split.parquet", index=False, compression="snappy")
    test_df.to_parquet(out_dir / "test_split.parquet", index=False, compression="snappy")
    logger.info("Saved train/test splits to %s", out_dir)

    print("\n=== Experiments Summary ===")
    print(exp_df.to_string(index=False))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to features.parquet or features.csv")
    p.add_argument("--output-dir", default="results", help="Where to write experiments and model artifacts")
    p.add_argument("--config", default="config.yaml", help="YAML config with seed, rf params, test_size")
    p.add_argument("--time-split", action="store_true", help="Use temporal split based on date_iso (train older / test newer)")
    p.add_argument("--per-sender", dest="per_sender", action="store_true", help="Compute per-sender style-distance feature using training data")
    p.add_argument("--min-sender-history", type=int, default=5, help="Minimum messages per sender to build a profile")
    p.add_argument("--sender-col", dest="sender_col", default="from_email", help="Column name for sender identity (default: from_email)")
    args = p.parse_args()
    main(args)
