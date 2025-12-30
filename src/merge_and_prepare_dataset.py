import pandas as pd
from pathlib import Path
import glob

def load_parquet_glob(pattern):
    files = sorted(glob.glob(pattern))
    dfs = []
    for f in files:
        dfs.append(pd.read_parquet(f))
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()

def harmonize_label(val, source):
    if source == "enron":
        return 0
    if pd.isna(val):
        return None
    try:
        v = str(val).strip().lower()
        if v in ("1","spam","phish","phishing","malicious"):
            return 1
        if v in ("0","ham","legitimate","legit","normal"):
            return 0
    except:
        return None
    try:
        return int(val)
    except:
        return None

def main():
    enron = load_parquet_glob("data/enron_parsed/*.parquet")
    phish = load_parquet_glob("data/phishing_parsed/*.parquet")
    print("Enron rows:", len(enron))
    print("Phishing rows:", len(phish))
    print("Phishing label counts:")
    print(phish["label"].value_counts(dropna=False))
    if not enron.empty:
        enron['source'] = 'enron'
        enron['label'] = 0
        if 'from_email' not in enron.columns:
            enron['from_email'] = enron['from'].str.extract(r'([\w\.-]+@[\w\.-]+\.\w+)', expand=False).fillna("")
        if 'from_domain' not in enron.columns:
            enron['from_domain'] = enron['from_email'].str.split('@').str[-1].fillna("")
        enron['body_masked'] = enron['body'].astype(str).str.replace(r'[\w\.-]+@[\w\.-]+\.\w+', '<EMAIL>', regex=True)
    if not phish.empty:
        phish['source'] = 'phishing'
        phish['label'] = phish['label'].apply(lambda v: harmonize_label(v, 'phishing'))
    combined = pd.concat([enron, phish], ignore_index=True, sort=False)
    if 'message_id' in combined.columns:
        has_mid = combined['message_id'].notna() & (combined['message_id'].astype(str).str.len() > 0)

        with_mid = combined[has_mid]
        without_mid = combined[~has_mid]

        with_mid = with_mid.drop_duplicates(subset=['message_id'], keep='first')

        combined = pd.concat([with_mid, without_mid], ignore_index=True)
    else:
        combined = combined.drop_duplicates(subset=['from', 'subject', 'date_iso'], keep='first')
    combined = combined[combined['label'].notna()]
    outdir = Path("data/combined")
    outdir.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(outdir/"combined_dataset.parquet", index=False, compression="snappy")
    combined.to_csv(outdir/"combined_dataset.csv", index=False)
    print("Saved combined dataset with shape:", combined.shape)

if __name__ == "__main__":
    main()
