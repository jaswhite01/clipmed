"""The nine candidate-selection patterns and the rule sets built from them. stdlib only."""
import re

NINE_PATTERNS = {
    "duration":    r"\bfor (?:the next |another |at least |a total of )?\d+ (?:day|week|month)s?\b",
    "x_duration":  r"\bx ?\d+ ?(?:d|days?|wks?|weeks?|mo|months?)\b",
    "until":       r"\buntil\b",
    "restart":     r"\b(?:restart|restarted|resume|resumed)\b",
    "taper":       r"\btaper(?:ed|ing)?\b",
    "stop_hold":   r"\b(?:stop|stopped|discontinue|discontinued|hold|held|d/c)\b",
    "start":       r"\b(?:start|started|begin|began|initiate|initiated)\b",
    "dose_change": r"\b(?:increase|increased|decrease|decreased|reduce|reduced|titrate|titrated|adjust|adjusted|change|changed)\b",
    "take_dose":   r"\btake\b.*\b(?:mg|mcg|tablets?|capsules?|daily|bid|tid|qd|qhs|prn)\b",
}
VERB = r"\b(?:start(?:ed)?|begin|began|initiate[d]?|restart(?:ed)?|resume[d]?|stop(?:ped)?|discontinue[d]?|hold|held|d/c|taper(?:ed|ing)?|increase[d]?|decrease[d]?|reduce[d]?|titrate[d]?|adjust(?:ed)?|change[d]?|take)\b"
EVID = (r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|ug|g|ml|units?|iu|meq)\b"
        r"|\b(?:tabs?|tablets?|caps?|capsules?|po|iv|sc|sq|im|inh|gtt|bid|tid|qid|qd|qhs|qam|qpm|prn|daily|nightly|weekly)\b"
        r"|\bq\d+h?\b")
DUR = "|".join(NINE_PATTERNS[k] for k in ("duration", "x_duration", "until"))


def _c(pattern):
    return re.compile(pattern, re.I)


COMPILED = {k: _c(v) for k, v in NINE_PATTERNS.items()}
_old_any, _verb, _evid, _dur = _c("|".join(NINE_PATTERNS.values())), _c(VERB), _c(EVID), _c(DUR)


def match_groups(sentence):
    """Names of the nine patterns that hit, in dictionary order."""
    return [k for k, p in COMPILED.items() if p.search(sentence)]


RULE_SETS = {
    "old_any":       lambda s: bool(_old_any.search(s)),
    "verb_only":     lambda s: bool(_verb.search(s)),
    "evidence_only": lambda s: bool(_evid.search(s)),
    "verb+evidence": lambda s: bool(_verb.search(s) and _evid.search(s)),
    "duration+evid": lambda s: bool(_dur.search(s) and _evid.search(s)),
    "new_any":       lambda s: bool((_verb.search(s) or _dur.search(s)) and _evid.search(s)),
}
