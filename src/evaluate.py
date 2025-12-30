import joblib
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from sklearn.metrics import ConfusionMatrixDisplay
import seaborn as sns

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

def discover_model_artifacts(results_dir=RESULTS_DIR):
    artifacts = []
    for path in sorted(results_dir.glob("*_*.joblib")):
        if path.name == "best_model.joblib":
            continue
        try:
            pack = joblib.load(path)
        except Exception:
            continue
        if isinstance(pack, dict) and 'model' in pack and 'cols' in pack:
            artifacts.append((path.stem, pack['model'], pack['cols']))
        else:
            artifacts.append((path.stem, pack, None))
    best_path = results_dir / "best_model.joblib"
    if best_path.exists():
        pack = joblib.load(best_path)
        if isinstance(pack, dict) and 'model' in pack and 'cols' in pack:
            artifacts.append(("best_model", pack['model'], pack['cols']))
    return artifacts

def load_test_split(path=RESULTS_DIR / "test_split.parquet"):
    if not path.exists():
        raise FileNotFoundError(f"Test split not found at {path}. Run train_models.py first.")
    df = pd.read_parquet(path)
    return df

def get_probs_and_preds(model, X):
    """Return (probs, preds). If predict_proba available, use it; else use decision_function."""
    try:
        probs = model.predict_proba(X)[:,1]
    except Exception:
        try:
            probs = model.decision_function(X)
            probs = (probs - probs.min()) / (probs.max() - probs.min() + 1e-12)
        except Exception:
            probs = None
    preds = model.predict(X)
    return probs, preds

def evaluate_models(artifacts, test_df):
    rows = []
    roc_plot_data = []
    pr_plot_data = []

    for name, model, cols in artifacts:
        if cols is None:
            try:
                cols = model.named_steps.get("clf").coef_.shape  # dummy to avoid error
            except Exception:
                cols = [c for c in test_df.columns if c not in ("label","source","message_id","body_text","body","body_masked")]
        if isinstance(cols, (tuple, np.ndarray)):
            cols = [c for c in test_df.columns if c not in ("label","source","message_id","body_text","body","body_masked")]
        X_test = test_df[cols].fillna(0).values
        y_test = test_df['label'].values.astype(int)

        probs, preds = get_probs_and_preds(model, X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average='binary', zero_division=0)
        roc_auc = roc_auc_score(y_test, probs) if probs is not None else np.nan
        ap = average_precision_score(y_test, probs) if probs is not None else np.nan

        rows.append({
            "model": name,
            "feature_set": name.split("_", 1)[-1] if "_" in name else name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "avg_precision": ap
        })

        if probs is not None:
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_plot_data.append((name, fpr, tpr, roc_auc))
            prec, rec, thr = precision_recall_curve(y_test, probs)
            pr_plot_data.append((name, rec, prec, ap))

        cm = confusion_matrix(y_test, preds)
        disp = ConfusionMatrixDisplay(cm, display_labels=[0,1])
        fig, ax = plt.subplots(figsize=(4,4))
        disp.plot(ax=ax, cmap="Blues", values_format='d')
        ax.set_title(f"Confusion matrix: {name}")
        fig.tight_layout()
        p = RESULTS_DIR / f"confusion_{name}.png"
        fig.savefig(p, dpi=300)
        plt.close(fig)

    metrics_df = pd.DataFrame(rows)
    return metrics_df, roc_plot_data, pr_plot_data

def plot_roc(roc_data, outpath=RESULTS_DIR / "roc_combined.png"):
    plt.figure(figsize=(8,6))
    for name, fpr, tpr, auc in roc_data:
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0,1],[0,1],"--", linewidth=0.7)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves (test set)")
    plt.legend(loc="lower right", fontsize="small")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()

def plot_pr(pr_data, outpath=RESULTS_DIR / "pr_combined.png"):
    plt.figure(figsize=(8,6))
    for name, rec, prec, ap in pr_data:
        plt.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall curves (test set)")
    plt.legend(loc="lower left", fontsize="small")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()

def save_tables(metrics_df, out_csv=RESULTS_DIR / "metrics_table.csv", out_tex=RESULTS_DIR / "metrics_table.tex"):
    metrics_df_sorted = metrics_df.sort_values(['f1','roc_auc'], ascending=False).reset_index(drop=True)
    metrics_df_sorted.to_csv(out_csv, index=False)
    with open(out_tex, "w") as fh:
        fh.write("% Auto-generated metrics table\n")
        fh.write("\\begin{tabular}{lrrrrr}\n")
        fh.write("\\toprule\n")
        fh.write("Model & Precision & Recall & F1 & ROC\\_AUC & AP \\\\\n")
        fh.write("\\midrule\n")
        for _, r in metrics_df_sorted.iterrows():
            fh.write(f"{r['model']} & {r['precision']:.3f} & {r['recall']:.3f} & {r['f1']:.3f} & {r['roc_auc']:.3f} & {r['avg_precision']:.3f} \\\\\n")
        fh.write("\\bottomrule\n")
        fh.write("\\end{tabular}\n")
    print(f"Saved metrics CSV to {out_csv} and LaTeX to {out_tex}")

def main():
    artifacts = discover_model_artifacts()
    if not artifacts:
        print("No model artifacts found in results/*.joblib. Expected lr_*.joblib and rf_*.joblib.")
        return
    test_df = load_test_split()
    test_df = test_df[test_df['label'].isin([0,1])].copy()
    artifacts_filtered = []
    for name, model, cols in artifacts:
        if cols is None:
            candidate_cols = [c for c in test_df.columns if c not in ("label","source","message_id","body","body_text","body_masked")]
            artifacts_filtered.append((name, model, candidate_cols))
        else:
            if all([c in test_df.columns for c in cols]):
                artifacts_filtered.append((name, model, cols))
            else:
                candidate_cols = [c for c in test_df.columns if c not in ("label","source","message_id","body","body_text","body_masked")]
                artifacts_filtered.append((name, model, candidate_cols))
    metrics_df, roc_data, pr_data = evaluate_models(artifacts_filtered, test_df)
    print("Metrics summary:\n", metrics_df)
    save_tables(metrics_df)
    if roc_data:
        plot_roc(roc_data)
    if pr_data:
        plot_pr(pr_data)
    print("Saved plots to results/")

if __name__ == "__main__":
    main()
