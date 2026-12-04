"""Small file helpers. stdlib only."""
import csv
import hashlib
import sys


def sha256(path):
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raise_csv_field_limit():
    """Allow very long CSV fields (call before reading notes)."""
    csv.field_size_limit(sys.maxsize)
