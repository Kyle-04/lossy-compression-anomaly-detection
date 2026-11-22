from pathlib import Path
import shutil
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "KPI" / "raw"
REPO_ROOT = RAW_ROOT / "KPI-Anomaly-Detection"
REPO_URL = "https://github.com/NetManAIOps/KPI-Anomaly-Detection.git"


def main():
    RAW_ROOT.mkdir(parents=True, exist_ok=True)

    if REPO_ROOT.exists():
        print(f"Dataset repository already exists: {REPO_ROOT}")
        return

    git = shutil.which("git")

    if git is None:
        raise RuntimeError("git is not available on PATH")

    subprocess.run(
        [
            git,
            "clone",
            "--depth",
            "1",
            REPO_URL,
            str(REPO_ROOT),
        ],
        check=True,
    )

    print(f"Downloaded dataset to: {REPO_ROOT}")


if __name__ == "__main__":
    main()
