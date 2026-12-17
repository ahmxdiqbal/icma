"""Draw entries to label with word labels (docs/segment-labels.md), keeping test entries out.

Half the sample has several chains and half one chain. Within each half a collection's chance grows
with the square root of its size, so small collections and their collectors' habits still appear.
At most a few entries come from one meaning group, and no entry shares a meaning group with the
gold sets in eval/gold/chain-wording/.
"""

import json
import math
import random
import sqlite3
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

BATCH_SIZE = 25
MAX_CHARS = 6000  # about the 99th percentile of entry length; longer entries are left out
PER_GROUP = 3


@dataclass(frozen=True, slots=True)
class Candidate:
    hadith_id: int
    book_id: int
    group_id: int
    chains: int
    chars: int


def _connect(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db}?immutable=1", uri=True)


def candidates(db: Path) -> list[Candidate]:
    """Every entry with at least one chain, in id order."""
    with _connect(db) as conn:
        rows = conn.execute(
            "SELECT h.id, h.book_id, h.group_id, length(h.nass), count(s.id) FROM hadiths h "
            "JOIN sanads s ON s.hadith_id = h.id GROUP BY h.id ORDER BY h.id"
        ).fetchall()
    return [Candidate(r[0], r[1], r[2] if r[2] is not None else -r[0], r[4], r[3]) for r in rows]


def held_out(gold_files: Iterable[Path], db: Path) -> tuple[set[int], set[int]]:
    """Entry ids and meaning groups the gold sets use."""
    ids: set[int] = set()
    groups: set[int] = set()
    for path in gold_files:
        selection = json.loads(path.read_text(encoding="utf-8"))["selection"]
        ids.update(selection.get("hadith_ids", []))
        if "group" in selection:
            groups.add(int(selection["group"]))
    if ids:
        marks = ",".join("?" * len(ids))
        with _connect(db) as conn:
            rows = conn.execute(f"SELECT group_id FROM hadiths WHERE id IN ({marks})", sorted(ids))
            groups.update(r[0] for r in rows if r[0] is not None)
    return ids, groups


def draw(
    pool: Sequence[Candidate],
    size: int,
    seed: int,
    exclude_ids: set[int],
    exclude_groups: set[int],
) -> list[Candidate]:
    """`size` entries, half with several chains, in a seeded random order."""
    rng = random.Random(seed)
    eligible = [
        c
        for c in pool
        if c.chars <= MAX_CHARS
        and c.hadith_id not in exclude_ids
        and c.group_id not in exclude_groups
    ]
    book_size = Counter(c.book_id for c in eligible)
    # Weighted sampling without replacement (Efraimidis and Spirakis): an entry's weight is
    # 1/sqrt(its collection's size), so a whole collection weighs sqrt(size).
    keyed = sorted(
        eligible, key=lambda c: rng.random() ** math.sqrt(book_size[c.book_id]), reverse=True
    )
    quota = {True: size // 2, False: size - size // 2}
    taken: list[Candidate] = []
    per_group: Counter[int] = Counter()
    for c in keyed:
        multi = c.chains > 1
        if quota[multi] and per_group[c.group_id] < PER_GROUP:
            taken.append(c)
            quota[multi] -= 1
            per_group[c.group_id] += 1
        if not any(quota.values()):
            break
    rng.shuffle(taken)
    return taken


def sample_json(taken: Sequence[Candidate], seed: int, excluded_groups: int) -> dict[str, object]:
    return {
        "seed": seed,
        "method": __doc__.strip() if __doc__ else "",
        "batch_size": BATCH_SIZE,
        "max_chars": MAX_CHARS,
        "per_group": PER_GROUP,
        "excluded_groups": excluded_groups,
        "entries": [
            {**asdict(c), "batch": f"batch-{k // BATCH_SIZE + 1:03d}"} for k, c in enumerate(taken)
        ],
    }
