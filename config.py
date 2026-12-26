from pathlib import Path

# Main project directory
BASE_DIR = Path(__file__).resolve().parent

# Project folders
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

# Dataset
DATA_PATH = DATA_DIR / "HiSeqV2.gz"

# AI chatbot
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

# Machine learning
RANDOM_STATE = 42
TEST_SIZE = 0.25

# Create folders if missing
for folder in [DATA_DIR, MODEL_DIR, OUTPUT_DIR]:
    folder.mkdir(exist_ok=True)

print("Project configuration loaded successfully!")