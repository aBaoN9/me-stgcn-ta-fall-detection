import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def catalog(available_only=True):
    core = json.loads((SAMPLES / "catalog.json").read_text(encoding="utf-8"))
    for item in core:
        if item.get("external"):
            item.update(dataset="CAUCAFall", group="cauca")
    external = json.loads((SAMPLES / "external_catalog.json").read_text(encoding="utf-8"))
    for item in external:
        key = item["id"]
        item.update(external=True, file=f"{key}.mp4", poster=f"{key}.jpg")
    return [item for item in core + external if not available_only or (SAMPLES / item["file"]).is_file()]
