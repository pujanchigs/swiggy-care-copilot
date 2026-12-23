"""All paths and settings are declared here, only once."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
POLICY_FILE = ROOT / "policy.md"

SEED = 42
TEST_SIZE = 0.20              # 80/20 split
N_ORDERS = 5000
N_TICKETS = 2100

HIGH_RISK = 0.60              # refund probability above this = "high"
MEDIUM_RISK = 0.35
MIN_CONFIDENCE = 0.40         # below this the agent asks a question instead of guessing

for folder in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    folder.mkdir(exist_ok=True)
