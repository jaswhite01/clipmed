"""Row ids of the label sheets: "doc:ix", "doc_ix", and what Excel makes of them. stdlib only."""
import re
from datetime import date, datetime


def parse_row_id(rid):
    """(doc, ix) from "d:i" or "d_i"."""
    d, i = rid.replace("_", ":").split(":")
    return int(d), int(i)


def decode_excel_row_id(s):
    """(doc, ix) from "d:i", "d_i", "d:i:00", or Excel's date/time rendering
    of d hours i minutes; None if nothing fits."""
    s = s.strip()
    m = re.fullmatch(r"(\d+)[:_](\d+)(?::\d+)?", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M %p", "%m/%d/%Y %H:%M"):
        try:
            t = datetime.strptime(s, fmt)
            return ((t.date() - date(1899, 12, 31)).days * 24 + t.hour, t.minute)
        except ValueError:
            pass
    for fmt in ("%I:%M:%S %p", "%H:%M:%S", "%I:%M %p", "%H:%M"):
        try:
            t = datetime.strptime(s, fmt)
            return (t.hour, t.minute)
        except ValueError:
            pass
    return None


def guard(s):
    """Stop Excel treating text as a formula."""
    return " " + s if s[:1] in ("=", "+", "-", "@") else s
