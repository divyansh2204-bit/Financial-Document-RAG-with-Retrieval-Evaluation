"""Validate every PDF in data/raw/ and write data/metadata/manifest.csv + validation reports."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bankrag.config import METADATA_DIR  # noqa: E402
from bankrag.corpus import validate_corpus, write_manifest, write_validation_report  # noqa: E402

if __name__ == "__main__":
    results = validate_corpus()
    write_manifest(results)
    write_validation_report(results, METADATA_DIR / "validation_report.json", METADATA_DIR / "VALIDATION_REPORT.md")
    for r in results:
        print(f"{r.doc_id:14s} pages={r.page_count:4d} ok={r.ok} flags={r.flags}")
    print("all ok:", all(r.ok for r in results))
