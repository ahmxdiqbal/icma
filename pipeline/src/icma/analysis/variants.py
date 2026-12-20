"""Attach a matn to every chain and group identical matns into variants. Deterministic."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from icma.analysis.wording import COMPLETE, ChainWording, extract_wordings
from icma.arabic import normalize
from icma.models import Span, Tradition

TextSource = Literal["extracted", "inherited", "missing"]


@dataclass(frozen=True, slots=True)
class ChainText:
    chain_id: int
    hadith_id: int
    text_ar: str | None
    source: TextSource


@dataclass(frozen=True, slots=True)
class Variant:
    id: str
    text_ar: str
    chain_ids: tuple[int, ...]


def wording_chain_texts(
    tradition: Tradition,
    matn_spans: Mapping[int, Sequence[Span]] | None = None,
) -> tuple[list[ChainText], list[str]]:
    """Attach each chain's complete matn using the local tagger's `matn_spans` + wording rules.

    Follows docs/chain-wording.md strictly: only `own`, `shared` and `lafz` carry a complete
    wording of their own, and only `same` (مثله) inherits another chain's wording. `similar`,
    `meaning`, `partial`, `reference` and `none` chains have no complete wording (`missing`).
    """
    names = {n.id: (n.name_ar, n.display_name_ar) for n in tradition.narrators}
    chains_by_hadith: dict[int, list[int]] = defaultdict(list)
    chain_objs = {c.id: c for c in tradition.chains}
    for c in tradition.chains:
        chains_by_hadith[c.hadith_id].append(c.id)

    records: dict[int, ChainWording] = {}
    hadith_by_id = {h.id: h for h in tradition.hadiths}
    for hadith in tradition.hadiths:
        h_chains = [chain_objs[cid] for cid in chains_by_hadith.get(hadith.id, ())]
        if not h_chains:
            continue
        spans = matn_spans.get(hadith.id) if matn_spans is not None else None
        for rec in extract_wordings(hadith, h_chains, names, matn_spans=spans):
            records[rec.chain_id] = rec

    complete_texts: dict[int, str] = {}
    for chain in tradition.chains:
        wording = records.get(chain.id)
        hadith = hadith_by_id[chain.hadith_id]
        if wording is not None and wording.basis in COMPLETE and wording.span is not None:
            piece = hadith.text_ar[wording.span.start : wording.span.end].strip()
            if piece:
                complete_texts[chain.id] = piece
        elif (
            len(chains_by_hadith[chain.hadith_id]) == 1
            and (wording is None or wording.basis == "none")
            and matn_spans is not None
            and (h_spans := matn_spans.get(chain.hadith_id))
        ):
            # Single-chain fallback when hadith-kg missed narrator mentions in the text.
            span = h_spans[0]
            piece = hadith.text_ar[span.start : span.end].strip()
            if piece:
                complete_texts[chain.id] = piece

    result: list[ChainText] = []
    warnings: list[str] = []
    for chain in tradition.chains:
        wording = records.get(chain.id)
        if chain.id in complete_texts:
            result.append(
                ChainText(chain.id, chain.hadith_id, complete_texts[chain.id], "extracted")
            )
        elif (
            wording is not None
            and wording.basis == "same"
            and wording.refers_to is not None
            and wording.refers_to in complete_texts
        ):
            result.append(
                ChainText(chain.id, chain.hadith_id, complete_texts[wording.refers_to], "inherited")
            )
        else:
            result.append(ChainText(chain.id, chain.hadith_id, None, "missing"))
            if wording is None or wording.basis == "none":
                warnings.append(
                    f"wording: chain {chain.id} (hadith {chain.hadith_id}) not aligned to text"
                )
    return result, warnings


def group_variants(texts: Sequence[ChainText]) -> list[Variant]:
    """Chains whose matns normalize to the same string share a variant. Largest first."""
    groups: dict[str, list[ChainText]] = defaultdict(list)
    for t in texts:
        if t.text_ar:
            groups[normalize(t.text_ar)].append(t)
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    return [
        Variant(f"V{i}", members[0].text_ar or "", tuple(sorted(m.chain_id for m in members)))
        for i, (_, members) in enumerate(ordered, start=1)
    ]
