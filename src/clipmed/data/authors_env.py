"""Makes the CLIP authors data/ code importable. stdlib only."""
import importlib.util
import sys
from unittest import mock

STUBS = ["boto3", "spacy", "stanfordnlp", "pendulum", "sklearn", "sklearn.metrics",
         "sklearn.metrics.pairwise", "scipy"]
NEEDED = ("convert_json_to_csv.py", "agreement.py", "utils.py", "tokenizers.py", "mimic_utils.py", "models.py")


def setup_environment(code_dir):
    """Mock the heavy imports and put code_dir (the authors' data/ folder) first on sys.path; exits if a file is missing or `tokenizers` is installed."""
    for need in NEEDED:
        if not (code_dir / need).exists():
            sys.exit(f"missing {need} in {code_dir}")
    if importlib.util.find_spec("tokenizers") is not None:
        sys.exit("a package named 'tokenizers' is installed in this env; use a venv without HuggingFace")
    for name in STUBS:
        sys.modules.setdefault(name, mock.MagicMock())
    sys.path.insert(0, str(code_dir))
