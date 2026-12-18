"""Central configuration, thresholds, feature definitions, and OHS color palette."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = Path("niosh_noise_data/NIOSH_dataset.xlsx")
OUTPUT_DIR = Path("outputs")
CHARTS_DIR = OUTPUT_DIR / "charts"
METRICS_DIR = OUTPUT_DIR / "metrics"
DASHBOARD_DIR = Path("dashboard")
DASHBOARD_DATA_PATH = DASHBOARD_DIR / "data" / "dashboard_data.json"

TARGET_COL = "NIOSH REL (dBA)"
NIOSH_REL_THRESHOLD = 85.0
OSHA_PEL_THRESHOLD = 90.0
MAE_BENCHMARK_DBA = 4.0
RANDOM_STATE = 42
TEST_SIZE = 0.30

BINARY_LABELS = ["Safe", "Not Safe"]

CATEGORICAL_PILLARS = [
    "NAICS Code",
    "NORA Sector",
    "Job Title",
    "Noise-generating activities",
    "Noise type (C/IMP/I)",
]

MODEL_FEATURES = [
    "NAICS Code",
    "Job Title",
    "Noise-generating activities",
    "Noise type (C/IMP/I)",
]

TE_COLS = ["Job Title", "Noise-generating activities"]
LE_COLS = ["NAICS Code", "Noise type (C/IMP/I)"]

DATASET_TITLE = "NIOSH HHE Occupational Noise Exposure Analytics & Predictive Modeling"
DATASET_CITATION = (
    "National Institute for Occupational Safety and Health (NIOSH). (2024). "
    "NIOSH Health Hazard Evaluation Program noise measurements [Data set]. "
    "Centers for Disease Control and Prevention (CDC)."
)
DATASET_CITATION_URL = (
    "https://data.cdc.gov/National-Institute-for-Occupational-Safety-and-Hea/"
    "NIOSH-Health-Hazard-Evaluation-Program-Noise-Measu/87ea-ip25/about_data"
)

# Colorblind-safe OHS visual palette
OHS_PALETTE = {
    "navy": "#0F2942",
    "teal": "#0D7377",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "light_bg": "#F8FAFC",
    "grid": "#E2E8F0",
    "safe": "#0D7377",
    "warning": "#D97706",
    "danger": "#B91C1C",
}
