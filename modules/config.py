from pathlib import Path

def get_repo_root() -> Path:
    """
    Returns the root path of the repo by searching for a .git folder or README.md.
    """
    current = Path(__file__).parent
    while current != current.parent:
        if (current / ".git").exists() or (current / "README.md").exists():
            return current
        current = current.parent
    return Path.cwd()  # fallback

# Optional: sofortigen Zugriff auf Repo root
REPO_ROOT = get_repo_root()
DATA_DIR = REPO_ROOT / "data"
REPORT_DIR = REPO_ROOT / "reports"
MODEL_DIR = REPO_ROOT / "models"
REPORT_DIR.mkdir(exist_ok=True)
