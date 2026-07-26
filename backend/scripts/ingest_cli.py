"""Corpus ingestion CLI.

python -m scripts.ingest_cli --recreate     # rebuild the index from scratch
python -m scripts.ingest_cli                # incremental (skips unchanged)
python -m scripts.ingest_cli --stats        # show what is currently indexed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script from backend/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.logging_config import configure_logging, get_logger
from app.rag.ingest import ingest_directory
from app.rag.store import get_store

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest the medical PDF corpus into Qdrant.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=settings.corpus_dir,
        help=f"directory of PDFs (default: {settings.corpus_dir})",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="drop and rebuild the collection before ingesting",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-index documents even if unchanged",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="print collection stats and exit",
    )
    args = parser.parse_args()

    configure_logging()
    store = get_store()

    if args.stats:
        exists = store.collection_exists()
        print(f"collection : {settings.qdrant_collection}")
        print(f"exists     : {exists}")
        print(f"chunks     : {store.count() if exists else 0}")
        return 0

    if args.recreate:
        print(f"WARNING: --recreate will DELETE the '{settings.qdrant_collection}' collection.")
        reply = input("Type 'yes' to continue: ").strip().lower()
        if reply != "yes":
            print("aborted.")
            return 1

    report = ingest_directory(
        corpus_dir=args.corpus,
        recreate=args.recreate,
        force=args.force,
    )

    print("\n" + "=" * 60)
    print("INGESTION REPORT")
    print("=" * 60)
    print(f"documents processed : {report.documents_processed}")
    print(f"documents skipped   : {report.documents_skipped}")
    print(f"chunks indexed      : {report.chunks_indexed}")
    print(f"duration            : {report.duration_s}s")
    print(f"total in collection : {store.count()}")

    if report.failures:
        print(f"\nfailures ({len(report.failures)}):")
        for f in report.failures:
            print(f"  - {f}")
        return 1

    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
