from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GRAPH_DIR = DATA_DIR / "graphs"
FAISS_DIR = DATA_DIR / "faiss"
RAW_TXT_DIR = DATA_DIR / "raw_logs"

EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

PROVIDER = "google"
MODEL_NAME = "models/gemini-2.0-flash"
MAX_TOKENS = 256
TOP_P = 0.9

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
