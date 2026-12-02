"""Verify every supplied payload with the package manifest (no dependencies)."""
from pathlib import Path
import hashlib
def main():
    root=Path(__file__).resolve().parent
    entries=(root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in entries:
        expected,name=line.split('  ',1)
        p=root/name;h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
        if h.hexdigest()!=expected:raise SystemExit(f'Checksum mismatch: {name}')
    print(f'Verified {len(entries)} files.')
if __name__=='__main__':main()

