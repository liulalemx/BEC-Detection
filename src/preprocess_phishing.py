import argparse, re, logging
from pathlib import Path
import pandas as pd
import dateutil.parser as dparser
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("preprocess_phish")

EMAIL_RE = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+', flags=re.I)
URL_RE = re.compile(r'https?://[^\s,;]+', flags=re.I)
PHONE_RE = re.compile(r'(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}')

def extract_first_email(header):
    if pd.isna(header) or not isinstance(header, str):
        return "", ""
    m = EMAIL_RE.search(header)
    if m:
        email = m.group(0)
        domain = email.split('@')[-1].lower()
        return email, domain
    return "", ""

def parse_date_safe(ds):
    if pd.isna(ds) or not ds:
        return "", ""
    try:
        iso = dparser.parse(str(ds), fuzzy=True).isoformat()
        return str(ds), iso
    except Exception:
        return str(ds), ""

def mask_pii(text):
    if pd.isna(text) or not isinstance(text, str):
        return ""
    t = EMAIL_RE.sub("<EMAIL>", text)
    t = PHONE_RE.sub("<PHONE>", t)
    return t

def process_file(input_csv, output_dir, source_name, chunksize=2000):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = pd.read_csv(input_csv, chunksize=chunksize, iterator=True, dtype=str, encoding='latin1', low_memory=True)
    part = 0
    total = 0
    for chunk in tqdm(reader, desc=f"{source_name} chunks"):
        rows = []
        for idx, row in chunk.iterrows():
            sender_raw = row.get("sender") or row.get("from") or row.get("mailfrom") or ""
            recipient_raw = row.get("recipient") or row.get("to") or row.get("rcptTo") or ""
            subject = row.get("subject") or ""
            body = row.get("body") or row.get("message") or ""
            date_raw_input = row.get("date") or row.get("timestamp") or ""
            date_raw, date_iso = parse_date_safe(date_raw_input)
            from_email, from_domain = extract_first_email(sender_raw)
            urls = ";".join(URL_RE.findall(str(body)))
            # mask body
            body_masked = mask_pii(body)
            rows.append({
                "message_id": row.get("id") or "",
                "source": source_name,
                "label": row.get("label") or row.get("class") or "",
                "from": sender_raw,
                "from_email": from_email,
                "from_domain": from_domain,
                "to": recipient_raw,
                "date_raw": date_raw,
                "date_iso": date_iso,
                "subject": subject,
                "body": body,
                "body_masked": body_masked,
                "urls": urls
            })
        outp = output_dir / f"{source_name}_part_{part:05d}.parquet"
        pd.DataFrame(rows).to_parquet(outp, index=False, compression="snappy")
        part += 1
        total += len(rows)
    logger.info("Wrote %d rows in %d parts to %s", total, part, output_dir)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input-csv", required=True)
    p.add_argument("--output-dir", default="data/phishing_parsed")
    p.add_argument("--source", required=True, help="source name e.g. ceas, nazario, nigerian, spamassassin")
    p.add_argument("--chunksize", type=int, default=2000)
    args = p.parse_args()
    process_file(args.input_csv, args.output_dir, args.source, chunksize=args.chunksize)
