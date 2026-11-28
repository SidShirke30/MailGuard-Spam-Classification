"""Download the official UCI SMS Spam Collection into data/messages.csv."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import csv

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_CSV = DATA_DIR / "messages.csv"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading the UCI SMS Spam Collection...")
    with urlopen(DATA_URL, timeout=60) as response:
        archive_bytes = response.read()

    with ZipFile(BytesIO(archive_bytes)) as archive:
        source_name = next(
            (name for name in archive.namelist()
             if name.replace("\\", "/").endswith("SMSSpamCollection")),
            None
        )
        if source_name is None:
            raise FileNotFoundError("SMSSpamCollection was not found in the UCI ZIP.")
        raw_text = archive.read(source_name).decode("utf-8", errors="replace")

    rows = []
    for line in raw_text.splitlines():
        if "\t" not in line:
            continue
        label, message = line.split("\t", 1)
        label, message = label.strip().lower(), message.strip()
        if label in {"ham", "spam"} and message:
            rows.append((label, message))

    rows = list(dict.fromkeys(rows))
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "message"])
        writer.writerows(rows)

    ham_count = sum(label == "ham" for label, _ in rows)
    spam_count = sum(label == "spam" for label, _ in rows)
    print(f"Saved {len(rows):,} messages to {OUTPUT_CSV}")
    print(f"Ham: {ham_count:,} | Spam: {spam_count:,}")
    print("Now run: python app.py")

if __name__ == "__main__":
    main()
