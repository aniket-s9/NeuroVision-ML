"""
Central Configuration for EEG Eye State Machine Learning Project.
"""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

# Ensure directories exist
for p in [DATA_DIR, RESULTS_DIR, MODELS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Random Seed for Reproducibility
RANDOM_STATE = 42

# Dataset Properties
UCI_DATASET_ID = 264
TARGET_COL = "eyeDetection"
FEATURE_COLS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

# Electrode Anatomical Groupings
ELECTRODE_GROUPS = {
    "frontal": ["AF3", "F7", "F3", "AF4", "F4", "F8"],
    "temporal": ["FC5", "T7", "FC6", "T8"],
    "parietal": ["P7", "P8"],
    "occipital": ["O1", "O2"]
}

# Left-Right Homologous Electrode Pairs
HEMISPHERE_PAIRS = [
    ("AF3", "AF4"),
    ("F3", "F4"),
    ("F7", "F8"),
    ("FC5", "FC6"),
    ("T7", "T8"),
    ("P7", "P8"),
    ("O1", "O2")
]
