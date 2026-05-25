from pathlib import Path
import subprocess
import sys


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = (
    Path(__file__)
    .resolve()
    .parent
)


# ============================================================
# SCRIPT PATHS
# ============================================================

DATA_SCRIPT = (
    ROOT
    / "Scripts"
    / "frc_data_set_creation_script.py"
)

MODEL_SCRIPT = (
    ROOT
    / "Scripts"
    / "frc_bid_model.py"
)


# ============================================================
# HELPERS
# ============================================================

def run_script(script_path):

    print("\n" + "=" * 60)
    print(f"RUNNING: {script_path.name}")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=ROOT,
    )

    if result.returncode != 0:

        raise RuntimeError(
            (
                f"Script failed: "
                f"{script_path.name}"
            )
        )

    print(f"\nCompleted: {script_path.name}")


# ============================================================
# MAIN
# ============================================================

def main():

    run_script(DATA_SCRIPT)

    run_script(MODEL_SCRIPT)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()