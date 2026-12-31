"""Build the submission ZIP and test it in an empty folder (run from the project root).

python scripts/build_submission.py path/to/report.pdf
"""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "outputs" / "Parking_Occupancy_Bytyqi_Krapl.zip"
FOLDERS = ["artifacts", "results", "demo/frames", "scripts", "archive"]
# Copies under the file names of the approved plan. Source -> name in the ZIP.
COPIES = {"README": "README.md", "artifacts/original_run/config.json": "config.json",
          "artifacts/data/spaces.json": "spaces.json", "artifacts/data/split_manifest.csv": "split_manifest.csv",
          "artifacts/data/exclusions.csv": "exclusions.csv", "artifacts/data/weather_coverage.csv": "weather_coverage.csv",
          "results/metrics_by_group.csv": "results.csv", "results/predictions.csv": "predictions.csv",
          "requirements.txt": "requirements.txt", "decision_log.txt": "decision_log.txt",
          "artifacts/original_run/frozen_selection.json": "frozen_selection.json",
          "dashboard/Project_Dashboard.html": "dashboard/Project_Dashboard.html",
          "dashboard/Project_Dashboard_Backup.pdf": "dashboard/Project_Dashboard_Backup.pdf", "parking_occupancy.ipynb": "parking_occupancy.ipynb"}
FORBIDDEN = (b"@gmail", b"/Users/", b"ghp_", b"sk-ant", b"Bearer ")


def main():
    files = {name: ROOT / source for source, name in COPIES.items()}
    files["Project_Report.pdf"] = Path(sys.argv[1])
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.name != ".DS_Store" and "__pycache__" not in path.parts:
                files[str(path.relative_to(ROOT))] = path
    for name, path in files.items():
        if name == "scripts/build_submission.py":        # contains the word list itself
            continue
        if path.suffix in ("", ".csv", ".json", ".ipynb", ".py", ".txt", ".html"):
            content = path.read_bytes()
            assert not any(word in content for word in FORBIDDEN), f"Private text in {name}"
    TARGET.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(TARGET, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
    print(f"{TARGET.name}: {len(files)} files, {TARGET.stat().st_size / 1e6:.1f} MB")

    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(TARGET) as archive:
            assert archive.testzip() is None
            archive.extractall(folder)
        root = Path(folder)
        assert len(list((root / "artifacts/archived_run/checkpoints").glob("V*_seed*.pt"))) == 18
        notebook = json.loads((root / "parking_occupancy.ipynb").read_text(encoding="utf-8"))
        code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        assert all(c["execution_count"] for c in code), "Notebook contains cells that were not executed"
        assert not any(o["output_type"] == "error" for c in code for o in c["outputs"])
        with (root / "predictions.csv").open(encoding="utf-8", newline="") as stream:
            rows = sum(1 for _ in csv.reader(stream)) - 1
        assert rows == 18 * (1200 + 1198), rows
        for name in ("decision_log.txt", "frozen_selection.json", "dashboard/Project_Dashboard.html", "Project_Report.pdf"):
            assert (root / name).stat().st_size > 500, name
        same = json.loads((root / "frozen_selection.json").read_text(encoding="utf-8"))
        assert (same["selected_variant"], same["seed"]) == ("V5", 43)
        subprocess.run([sys.executable, "scripts/quick_check.py"], cwd=root, check=True)
    print("Clean-folder test passed. SHA-256", hashlib.sha256(TARGET.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
