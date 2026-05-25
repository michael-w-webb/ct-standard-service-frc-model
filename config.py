from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)

# ============================================================
# CORE DIRECTORIES
# ============================================================

DATA_DIR = (
    PROJECT_ROOT
    / "Data"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "Output"
)

SCRIPT_DIR = (
    PROJECT_ROOT
    / "Scripts"
)


# ============================================================
# VALIDATION
# ============================================================

def validate_config():

    required_dirs = [
        DATA_DIR,
        OUTPUT_DIR,
        SCRIPT_DIR,
    ]

    for p in required_dirs:

        if not p.exists():

            raise FileNotFoundError(
                f"Missing directory: {p}"
            )


validate_config()