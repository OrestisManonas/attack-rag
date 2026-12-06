"""Project-wide settings: data version, paths, model names and seeds.

Everything that affects a result lives here, so a results file can record it.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
TECHNIQUES_PATH = DATA_DIR / "techniques.jsonl"
MANIFEST_PATH = DATA_DIR / "manifest.json"
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "cache"  # saved LLM answers (git-ignored)

# Pinned MITRE ATT&CK release. The file name in attack-stix-data never changes for a
# version, and the sha256 check catches any difference anyway.
ATTACK_VERSION = "20.1"
ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
    f"enterprise-attack/enterprise-attack-{ATTACK_VERSION}.json"
)
ATTACK_SHA256 = "539a843a7b53ed9749740b2123dddae3726b1a4831841c32aca740b011b910b5"
RAW_PATH = RAW_DIR / f"enterprise-attack-{ATTACK_VERSION}.json"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Exact Hugging Face commit of the model, so embeddings can't change under us.
EMBED_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
EMBED_MAX_TOKENS = 512  # bge-small silently ignores anything after this

# Chunking: each chunk body gets at most this many tokens (counted with the model's own
# tokenizer). The rest of the 512 is left for the header repeated on every chunk.
CHUNK_MAX_TOKENS = 400
SEED = 42
