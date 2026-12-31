"""Two-minute check without the 5 GB dataset (run from the project root: python scripts/quick_check.py).

Loads the submitted model, predicts the example frames in demo/frames and compares every prediction with the stored
test predictions. The functions are taken from parking_occupancy.ipynb, so crop, preprocessing and model code are
exactly the notebook's. The stored predictions are read only after predicting.
"""
import ast
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "artifacts/original_run/checkpoints/V5_seed43.pt"      # the officially selected model
WANTED = {"CNN_CROP_SIZE", "VARIANTS", "FREE_COLOR", "masked_rgb_crop", "extract_space_rgb", "SmallCNN",
          "count_parameters", "standardize", "predict_logits", "frame_to_logits", "draw_label", "predict_parking"}


def notebook_definitions(spaces):
    """Execute only the wanted imports, constants, functions and classes of the notebook."""
    scope, found = {"json": json, "CNN_SPACES": spaces}, set()
    notebook = json.loads((ROOT / "parking_occupancy.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            names = {getattr(node, "name", None)}
            if isinstance(node, ast.Assign):
                names = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
            library = isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                part in ast.unparse(node) for part in ("numpy", "torch", "PIL"))
            if library or (names & WANTED) - found:
                exec(compile(ast.Module([node], []), "parking_occupancy.ipynb", "exec"), scope)
                found |= names & WANTED
    return scope


def main():
    for line in (ROOT / "artifacts/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT / "artifacts" / name).read_bytes()).hexdigest() == digest, f"Changed file: {name}"
    print("Stored artifacts match their SHA-256 list")

    spaces = json.loads((ROOT / "artifacts/data/spaces.json").read_text(encoding="utf-8"))
    nb = notebook_definitions(spaces)
    torch, Image = nb["torch"], nb["Image"]
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)     # our own file, hash checked above
    model = nb["SmallCNN"](**saved["spec"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    parameters = nb["count_parameters"](model)
    assert (saved["variant"], saved["seed"], parameters) == ("V5", 43, 19_522)
    trained = dict(model=model, mean=saved["channel_mean"], std=saved["channel_std"], device="cpu",
                   class_index=saved["class_index"])
    print(f"Loaded V5 seed 43 with {parameters:,} parameters")

    results = {}
    for path in sorted((ROOT / "demo/frames").glob("*.jpg")):
        stamp = datetime.strptime(path.stem, "%Y-%m-%d_%H_%M_%S")
        with Image.open(path) as image:
            results[path.name] = nb["predict_parking"](image, spaces, trained, timestamp=stamp)
        output = ROOT / "demo/output" / f"{path.stem}.png"
        output.parent.mkdir(exist_ok=True)
        results[path.name][0].save(output)

    with (ROOT / "artifacts/original_run/test_predictions.csv").open(encoding="utf-8", newline="") as stream:
        stored = [row for row in csv.DictReader(stream) if row["frame_id"].rsplit("/", 1)[-1] in results]
    names = {"0": "free", "1": "occupied", "free": "free", "occupied": "occupied"}
    for row in stored:
        prediction = results[row["frame_id"].rsplit("/", 1)[-1]][1][row["space_id"]]
        assert prediction["label"] == names[row["predicted"]], row
    for name, (_, predictions, free) in results.items():
        errors = [r["space_id"] for r in stored if r["frame_id"].endswith(name) and r["label"] != r["predicted"]]
        print(f"{name}: {free} free, {len(predictions) - free} occupied; differs from annotation at: {errors or 'none'}")
    print(f"All {len(stored)} predictions equal the stored ones. Annotated pictures: demo/output/")


if __name__ == "__main__":
    main()
