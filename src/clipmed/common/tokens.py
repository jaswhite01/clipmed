"""Parsers for token-list sentence cells. stdlib only."""
import ast


def parse_tokens(cell):
    """Strict: the cell must be a list literal. No fallback."""
    return [str(t) for t in ast.literal_eval(cell)]


def tokens_or_split(cell):
    """List literal if the cell is a string starting with "[", else str(cell).split(); NaN gives ["nan"]."""
    if isinstance(cell, str) and cell.startswith("["):
        return [str(t) for t in ast.literal_eval(cell)]
    return str(cell).split()


def tokens_lower(cell):
    """Lower-cased tokens; the cell must be a string (a NaN cell raises)."""
    if cell.startswith("["):
        return [str(t).lower() for t in ast.literal_eval(cell)]
    return cell.lower().split()


def _parse_list(x):
    try:
        v = ast.literal_eval(x)
        return v if isinstance(v, list) else None
    except (ValueError, SyntaxError):
        return None


def _isna(x):
    """pandas.isna for the values a CSV cell can take: None or a float NaN."""
    if x is None:
        return True
    try:
        return bool(x != x)
    except (TypeError, ValueError):
        return False


def sentence_text(cell):
    """Sentence as one string: a list literal is joined with spaces, a non-list "[..." cell is returned as is, NaN gives ""."""
    if isinstance(cell, str) and cell.lstrip().startswith("["):
        toks = _parse_list(cell)
        if toks is not None:
            return " ".join(map(str, toks))
    return "" if _isna(cell) else str(cell)
