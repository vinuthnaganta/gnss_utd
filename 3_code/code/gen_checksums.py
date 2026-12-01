import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def sha256_file(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
        return hasher.hexdigest()

def main():
    raw_dir = ROOT / "1_raw_data"
    final_path = raw_dir / "SHA256SUMS.txt"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Main directory {raw_dir} not found.")

    entries = []
    for root, _, files in os.walk(raw_dir):
        for fname in files:
            if fname in {"SHA256SUMS.txt", ".DS_Store", "Thumbs.db"}:
                continue

            full_path = os.path.join(root, fname)
            rel_path = os.path.relpath(full_path, raw_dir).replace("\\", "/")
            digest = sha256_file(full_path)
            entries.append((rel_path, digest))

        entries.sort(key=lambda x: x[0])

        with open(final_path, "w", encoding="utf-8", newline="\n") as f:
            for rel_path, digest in entries:
                f.write(f"{digest}  {rel_path}\n")
    print(f"Wrote {len(entries)} entries to {final_path}.")

if __name__ == "__main__":
    main()