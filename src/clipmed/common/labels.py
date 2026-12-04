"""CLIP label names and order, training markers and the id offset. stdlib only.

LABEL_TYPES and LABEL2ABBREV are copied from sentclf/constants.py:5-21 of asappresearch/clip
(commit 405cad94de099739822aaf2170105fc0dd569234).
"""
LABEL_TYPES = [
    "I-Imaging-related followup",
    "I-Appointment-related followup",
    "I-Medication-related followups",
    "I-Procedure-related followup",
    "I-Lab-related followup",
    "I-Case-specific instructions for patient",
    "I-Other helpful contextual information",
]

LABEL2ABBREV = {
    "I-Imaging-related followup": "Imaging",
    "I-Appointment-related followup": "Appointment",
    "I-Medication-related followups": "Medication",
    "I-Procedure-related followup": "Procedure",
    "I-Lab-related followup": "Lab",
    "I-Case-specific instructions for patient": "Patient instructions",
    "I-Other helpful contextual information": "Other",
}

LABEL_COLS = [LABEL2ABBREV[l].lower().replace(" ", "_") for l in LABEL_TYPES]

ETUDE_ATTR = {l: "_".join(w.capitalize() for w in l.split("_")) for l in LABEL_COLS}

MED_LABEL = "I-Medication-related followups"
MED_COL = "medication"
MED_INDEX = LABEL_TYPES.index(MED_LABEL)

# Added MIMIC-IV rows get doc_id + OFFSET.
OFFSET = 1_000_000

# Markers in the `labels` cell of added rows; read by training/labeler.py.
MARK_UNLABELED = "UNLABELED"
MARK_MEDONLY = "MEDONLY"
