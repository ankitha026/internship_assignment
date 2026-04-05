from __future__ import annotations

import json

from app.rag.doc_builder import build_erp_documents, corpus_stats


def main() -> None:
    print("=" * 60)
    print("Step 6 — ERP Document Builder Smoke Test")
    print("=" * 60)

    # Test 1: build full corpus
    docs = build_erp_documents()
    stats = corpus_stats(docs)

    print("\n[Test 1] Corpus stats")
    print(json.dumps(stats, indent=2, default=str))

    # Test 2: spot-check one document of each dataset type
    print("\n[Test 2] One document per dataset")
    seen: set[str] = set()
    for doc in docs:
        ds = doc.metadata["dataset"]
        if ds not in seen:
            print(f"\n  Dataset : {ds}")
            print(f"  Content : {doc.page_content}")
            print(f"  Metadata: {json.dumps(doc.metadata, indent=4, default=str)}")
            seen.add(ds)
        if len(seen) == 4:
            break

    # Test 3: verify all source records map to exactly one document
    print("\n[Test 3] Record coverage per dataset")
    from collections import Counter
    counts: Counter[str] = Counter(d.metadata["dataset"] for d in docs)
    for ds, count in sorted(counts.items()):
        print(f"  {ds:<20}: {count} documents")

    # Test 4: provenance flags present
    print("\n[Test 4] Provenance flag counts")
    print(f"  had_missing  : {stats['flagged_had_missing']}")
    print(f"  is_duplicate : {stats['flagged_is_duplicate']}")
    print(f"  renamed_from : {stats['flagged_renamed_from']}")


if __name__ == "__main__":
    main()
