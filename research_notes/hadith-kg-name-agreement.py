"""How often do hadith-kg's narrator names (marked spans in the text) agree with its chains?

A chain agrees when its narrators, read from the collector's teacher back, appear among the entry's
marked names in the same order. About 85K chains lack their collector, so a chain's position 0 is
sometimes the first narrator in the text; both readings are tried. Gap placeholders are ignored.

Run: python -I research_notes/hadith-kg-name-agreement.py data/raw/hadith-kg/hadith-kg.db \
    corrections/hadith-kg.json

Result on 2026-11-08: single-chain entries 290,526 of 302,229 exact (96%); multi-chain entries
80,378 of 95,213 with every chain agreeing (84%); of the 26 corrected ʿUbāda chains, 22 still agree,
so agreement does not catch errors about which narrator belongs to which chain.
"""

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import groupby
from pathlib import Path

GAPS = {30000, 30001, 30002, 1131}


def is_subsequence(seq: Sequence[int], ids: Iterable[int]) -> bool:
    it = iter(ids)
    return all(any(x == y for y in it) for x in seq)


def fits(chain: Sequence[int], ids: Sequence[int]) -> bool:
    return is_subsequence(chain[1:], ids) or is_subsequence(chain, ids)


def load_chains(conn: sqlite3.Connection) -> dict[int, list[tuple[int, list[int]]]]:
    chains: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    rows = conn.execute(
        "SELECT s.hadith_id, s.id, r.rawi_id FROM sanads s JOIN sanad_rawis r ON r.sanad_id = s.id "
        "ORDER BY s.hadith_id, s.id, r.pos"
    )
    for (hid, sid), grp in groupby(rows, key=lambda r: (r[0], r[1])):
        chains[hid].append((sid, [r[2] for r in grp if r[2] not in GAPS]))
    return chains


def main(db: str, corrections: str) -> None:
    conn = sqlite3.connect(f"file:{db}?immutable=1", uri=True)
    chains = load_chains(conn)
    corrected = json.loads(Path(corrections).read_text(encoding="utf-8"))["corrections"]
    fixed = {x["chain_id"] for x in corrected}
    stats: Counter[str] = Counter()
    mentions = conn.execute(
        "SELECT hadith_id, rawi_id FROM hadith_rawis ORDER BY hadith_id, seq"
    )
    for hid, grp in groupby(mentions, key=lambda r: r[0]):
        entry_chains = chains.get(hid)
        if not entry_chains:
            continue
        ids = [r[1] for r in grp if r[1] not in GAPS]
        ok = [fits(chain, ids) for _, chain in entry_chains]
        for (sid, _), agrees in zip(entry_chains, ok, strict=True):
            if sid in fixed:
                stats["corrected_chains_" + ("agreeing" if agrees else "flagged")] += 1
        kind = "single" if len(entry_chains) == 1 else "multi"
        stats[kind] += 1
        stats[kind + "_all_agree"] += all(ok)
        if kind == "single":
            chain = entry_chains[0][1]
            stats["single_exact"] += ids in (chain, chain[1:])
    for key, value in sorted(stats.items()):
        print(f"{key:32} {value:>8}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
