"""Render the 400 uncertain entries from data/tagger/active_r1/pool_400.jsonl into
16 blind labeling packets (25 entries each) for independent Flash + Pro labeling.

Each packet contains ONLY:
- Raw vocalized Arabic text
- Exact word-indexed normalized words (0..N-1)
- Chains from hadith-kg (with [صحابي] on Companions)
- Book name & hadith type
NO draft predictions from our local model (strictly blind to avoid anchoring bias).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))

from icma.segments import words  # noqa: E402

POOL_PATH = ROOT / "data/tagger/active_r1/pool_400.jsonl"
PKT_DIR = ROOT / "data/tagger/active_r1/packets"
TYPE_AR = {0: "قدسي", 1: "مرفوع", 2: "موقوف", 3: "مقطوع"}


def render_entry(rec: dict) -> str:
    hid = rec["hadith_id"]
    w = rec["words"]
    n = len(w)
    indexed = " ".join(f"{i}:{tok}" for i, tok in enumerate(w))
    chains = rec.get("chains", [])
    chain_lines = []
    for idx, ch in enumerate(chains[:6], 1):
        chain_lines.append(f"  C{idx}: " + " -> ".join(ch["narrators"]))
    if len(chains) > 6:
        chain_lines.append(f"  (+{len(chains) - 6} more chains)")
    tname = TYPE_AR.get(int(rec["type_no"]), str(rec["type_no"]))
    return (
        f"=== HADITH {hid} | Book: {rec['book_name']} | Type: {tname} | Words: 0..{n - 1} (count={n}) ===\n"
        f"TEXT:\n{rec['text_ar']}\n"
        f"CHAINS:\n" + ("\n".join(chain_lines) if chain_lines else "  (none)") + "\n"
        f"WORDS:\n{indexed}\n"
    )


def main() -> None:
    PKT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in POOL_PATH.open(encoding="utf-8")]
    assert len(rows) == 400, f"Expected 400 rows, got {len(rows)}"
    # Verify word counts match segments.words(text_ar)
    for r in rows:
        assert len(r["words"]) == len(words(r["text_ar"])), f"Word count mismatch on {r['hadith_id']}"

    pkt_size = 25
    manifest = []
    for k in range(0, len(rows), pkt_size):
        idx = k // pkt_size + 1
        chunk = rows[k : k + pkt_size]
        pkt_path = PKT_DIR / f"packet-{idx:02d}.txt"
        body = "\n".join(render_entry(r) for r in chunk)
        pkt_path.write_text(body, encoding="utf-8")
        manifest.append(
            {
                "packet": f"packet-{idx:02d}",
                "path": str(pkt_path),
                "hadith_ids": [r["hadith_id"] for r in chunk],
                "word_counts": {str(r["hadith_id"]): len(r["words"]) for r in chunk},
            }
        )
    (PKT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest)} blind packets (25 entries each = {len(rows)} total) to {PKT_DIR}")


if __name__ == "__main__":
    main()
