import argparse, re, logging
from pathlib import Path
import pandas as pd
from email import policy
from email.parser import Parser
from bs4 import BeautifulSoup
from tqdm import tqdm
import dateutil.parser as dparser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("preprocess_enron")

EMAIL_RE = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+', flags=re.I)
URL_RE = re.compile(r'https?://[^\s,;]+', flags=re.I)

def extract_first_email(header_value):
    if not header_value:
        return "", ""
    m = EMAIL_RE.search(header_value)
    if m:
        email = m.group(0)
        domain = email.split('@')[-1].lower()
        return email, domain
    return "", ""

def get_plain_text_from_msg(msg):
    if msg.is_multipart():
        parts = []
        for part in msg.walk():
            ctype = part.get_content_type()
            try:
                payload = part.get_content()
            except Exception:
                payload = part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    payload = payload.decode(errors="replace")
            if ctype == "text/plain" and payload:
                parts.append(payload)
            elif ctype == "text/html" and payload and not parts:
                soup = BeautifulSoup(payload, "html.parser")
                text = soup.get_text(separator="\n")
                parts.append(text)
        return "\n\n".join(parts).strip()
    else:
        try:
            payload = msg.get_content()
        except Exception:
            payload = msg.get_payload(decode=True)
            if isinstance(payload, bytes):
                payload = payload.decode(errors="replace")
        if payload:
            return payload if isinstance(payload, str) else str(payload)
    return ""

def parse_rfc822_message(raw):
    try:
        parser = Parser(policy=policy.default)
        msg = parser.parsestr(raw)
    except Exception:
        return {"message_id":"", "from":"", "to":"", "subject":"", "date_raw":"", "date_iso":"", "body":"", "urls":""}
    out = {}
    out["message_id"] = (msg.get("Message-ID") or msg.get("Message-Id") or "").strip()
    out["from"] = (msg.get("From") or "").strip()
    out["to"] = (msg.get("To") or "").strip()
    out["subject"] = (msg.get("Subject") or "").strip()
    date_raw = (msg.get("Date") or "").strip()
    out["date_raw"] = date_raw
    try:
        out["date_iso"] = dparser.parse(date_raw, fuzzy=True).isoformat()
    except Exception:
        out["date_iso"] = ""
    out["body"] = get_plain_text_from_msg(msg)
    out["urls"] = ";".join(URL_RE.findall(out["body"]))
    email, domain = extract_first_email(out["from"])
    out["from_email"] = email
    out["from_domain"] = domain
    return out

def process_csv(input_csv, output_dir, chunksize=1000, max_rows=0):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = pd.read_csv(input_csv, chunksize=chunksize, iterator=True, dtype=str, encoding='latin1', low_memory=True)
    part = 0
    total = 0
    for chunk in tqdm(reader, desc="enron chunks"):
        rows = []
        for idx, row in chunk.iterrows():
            raw = row.get("message") or row.get("Message") or ""
            parsed = parse_rfc822_message(raw)
            parsed["source"] = "enron"
            parsed["label"] = row.get("label", "") 
            rows.append(parsed)
        df_out = pd.DataFrame(rows)
        out_path = output_dir / f"enron_part_{part:05d}.parquet"
        df_out.to_parquet(out_path, index=False, compression="snappy")
        part += 1
        total += len(rows)
        if max_rows and total >= max_rows:
            break
    logger.info("Wrote %d rows in %d parts to %s", total, part, output_dir)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input-csv", required=True)
    p.add_argument("--output-dir", default="data/enron_parsed")
    p.add_argument("--chunksize", type=int, default=1000)
    p.add_argument("--max-rows", type=int, default=0)
    args = p.parse_args()
    process_csv(args.input_csv, args.output_dir, chunksize=args.chunksize, max_rows=args.max_rows)
