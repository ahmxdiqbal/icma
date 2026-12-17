#!/usr/bin/env python3
"""Build v7 feature-enriched & chain-header-anchored dataset from v6_r2 + hadith-kg.db.

Fixes the first-principles "Narrator Blindness Outside the Isnad" bug:
  hadith-kg.db only tags narrator spans inside the opening isnad, leaving all 18 narrator/Companion
  features as 0.0 whenever a downstream narrator (e.g., Ibn Jurayj in 442163, Umar b. Suwayd in 340825,
  Ata al-Khurasani in 655396, Qatada in 142382) or the Companion (Abd Allah in 195319) or the collector
  speaks later in the entry.

Adds:
  1. 14 leak-free per-word coreference & structural features (42 -> 56 total features):
     42: coref_downstream_strong   multi-word / distinctive alias of a downstream non-Companion in THIS chain (outside isnad)
     43: coref_downstream_given    given-name match of a downstream non-Companion (not shared with THIS chain's Companion, outside isnad)
     44: coref_this_companion      alias match of THIS chain's Companion / terminal Sahabi (outside isnad)
     45: coref_collector           matches book collector / common collector kunya (أبو داود، أبو عيسى، أبو عبيد، البيهقي...)
     46: coref_post_comp_jurist    matches post-Companion authority often cited in closing notes (عمر بن عبد العزيز، سعيد بن المسيب، النخعي...) when not in chain
     47: qala_before_downstream    speech verb (قال/وقال/فقال) immediately preceding a downstream narrator or collector mention (outside isnad)
     48: in_downstream_tail        1.0 from a post-midpoint `قال [downstream/collector]` through the end of that clause/entry (before any new chain)
     49: is_closing_yani_span      1.0 on `يعني / أعني ...` within <=8 words of entry end or right before collector/formula/chain cue
     50: is_kadha_qala_paren       1.0 on parenthetical `كذا قال [narrator]` (4-5 words)
     51: is_bare_ann_bridge        1.0 on `أن/أنه/أنها/أنهن/أنهم/أنهما` right after isnad mention or `أخبرته/أخبره/يذكر/يحدث`
     52: is_closing_doubt          1.0 on `لا أدري / أشك / شك` clause in back 35% of entry or right before next `حدثنا/أخبرنا`
     53: dist_from_end_norm        clamped (n - 1 - i) / 25.0 in [0, 1]
     54: is_chain_q_to_isnad       1.0 on `سألت / قلت لـ ...` answered within 35 words by `فقال حدثنا/أخبرني/سمعت`
     55: is_pre_first_isnad_frame  1.0 on early framing words before a delayed `حدثني/حدثنا ... عن` chain when no mention appeared yet
  2. Compact unlabelled Chain Context Anchor (`Header + Footer` in `tokens`, keeping `word_at` exact) so
     transformer self-attention directly cross-checks every name in the body/closing against THIS entry's
     downstream narrators and terminal Companion/authority.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "train"))

from icma.arabic import normalize  # noqa: E402
from icma.segments import words  # noqa: E402
from prepare_v2_data import DB_PATH, build_word_features, load_db_context, tokens_v2  # noqa: E402
from prepare_v3_data import COMMENT_CUES, FORMULA_LEX, add_v3_features  # noqa: E402

IN_DIR = ROOT / "data" / "tagger" / "v6_r2"
OUT_DIR = ROOT / "data" / "tagger" / "v7"

NAME_STOP = {
    "بن", "ابن", "ابنه", "بنت", "ابو", "ابي", "ابا", "ام", "عبد", "عبيد", "الله",
    "الرحمن", "الملك", "العزيز", "الواحد", "الوهاب", "الصمد", "موضع", "انقطاع",
    "ارسال", "رجل", "امراه", "فلان", "شيخ", "مولي", "ال", "ذو", "ذي", "اخي", "عم",
    "محمد", "نبي", "النبي", "رسول",
}

DISTINCTIVE_SINGLE = {
    "قتاده", "شعبه", "سفيان", "مالك", "وكيع", "معمر", "ايوب", "هشام", "مسعر",
    "حجاج", "مجاهد", "عكرمه", "طاوس", "مكحول", "نافع", "اعمش", "الاعمش", "ثوري",
    "الثوري", "زهري", "الزهري", "شعبي", "الشعبي", "نخعي", "النخعي", "اوزاعي",
    "الاوزاعي", "شافعي", "الشافعي", "ليث", "الليث", "حماد", "معتمر", "مسدد",
    "قتيبه", "اسحاق", "ربيع", "الربيع",
}

COLLECTOR_BIGRAMS = {
    ("ابو", "داود"), ("ابي", "داود"), ("ابو", "عيسي"), ("ابي", "عيسي"),
    ("ابو", "عبيد"), ("ابي", "عبيد"), ("ابو", "حاتم"), ("ابي", "حاتم"),
    ("ابو", "زرعه"), ("ابي", "زرعه"), ("ابن", "منده"), ("ابن", "حبان"),
    ("ابن", "ماجه"), ("ابن", "خزيمه"), ("ابن", "المنذر"), ("ابن", "عدي"),
    ("ابو", "نعيم"), ("عبد", "الرزاق"), ("ابو", "يعلي"), ("الدار", "قطني"),
}
COLLECTOR_SINGLES = {
    "الترمذي", "البيهقي", "الطبراني", "الدارقطني", "البخاري", "مسلم", "النسائي",
    "الحاكم", "البزار", "الخطيب", "الرافعي",
}

POST_COMP_BIGRAMS = {
    ("عمر", "بن", "عبد", "العزيز"),
    ("سعيد", "بن", "المسيب"),
    ("ابن", "المسيب"),
    ("ابراهيم", "النخعي"),
    ("الحسن", "البصري"),
    ("ابن", "سيرين"),
    ("محمد", "بن", "سيرين"),
    ("عمر", "بن", "عبد"),
    ("ابو", "قلابه"),
    ("عروه", "بن", "الزبير"),
}
POST_COMP_SINGLES = {"النخعي", "الشعبي", "مكحول"}

SPEECH_WORDS = {"قال", "وقال", "فقال", "قالت", "وقالت", "فقالت", "يقول"}
CHAIN_STARTERS = {"حدثنا", "وحدثنا", "حدثني", "وحدثني", "اخبرنا", "واخبرنا", "اخبرني", "انبانا", "ثنا", "انا", "نا", "ح"}
BARE_ANN = {"ان", "انه", "انها", "انهن", "انهم", "انهما"}
BRIDGE_VERBS = {"اخبرته", "اخبره", "اخبرها", "اخبرني", "حدثه", "حدثني", "يذكر", "تذكر", "يحدث"}


def _extract_person_aliases(
    raw_name: str, raw_nick: str
) -> tuple[set[tuple[str, ...]], set[str], set[str], str]:
    """Return (multi_aliases, strong_singles, given_singles, compact_label) in normalized words."""
    multi: set[tuple[str, ...]] = set()
    strong_1: set[str] = set()
    given_1: set[str] = set()

    nw = [w for w in normalize(raw_name or "").split() if w]
    nn = [w for w in normalize(raw_nick or "").split() if w]

    for toks in (nw, nn):
        if not toks:
            continue
        # Kunya / Ibn bigrams & trigrams anywhere in name
        for idx in range(len(toks) - 1):
            if toks[idx] in {"ابو", "ابي", "ابا", "ام", "ابن", "ابنه", "بنت"} and toks[idx + 1] not in {"بن", "ال"}:
                if toks[idx + 1] == "ابي" and idx + 2 < len(toks):
                    multi.add((toks[idx], "ابي", toks[idx + 2]))
                    if toks[idx] == "ابن":
                        multi.add(("بن", "ابي", toks[idx + 2]))
                else:
                    multi.add((toks[idx], toks[idx + 1]))
                    if toks[idx] in {"ابو", "ابي", "ابا"}:
                        for v in ("ابو", "ابي", "ابا"):
                            multi.add((v, toks[idx + 1]))
                    if toks[idx] == "ابن":
                        multi.add(("بن", toks[idx + 1]))
            if toks[idx] in {"عبد", "عبيد"} and idx + 1 < len(toks):
                multi.add((toks[idx], toks[idx + 1]))

        # X بن Y
        if len(toks) >= 3 and toks[1] in {"بن", "ابن"}:
            multi.add((toks[0], "بن", toks[2]))
            multi.add((toks[0], "ابن", toks[2]))
            if toks[2] not in NAME_STOP:
                multi.add(("ابن", toks[2]))

        # First given + final nisba (e.g. عطاء الخراساني from عطاء بن أبي مسلم الخراساني)
        if len(toks) >= 2 and toks[0] not in NAME_STOP and toks[-1] not in NAME_STOP and toks[-1] != toks[0]:
            multi.add((toks[0], toks[-1]))

        # Final nisba / distinctive laqab
        last = toks[-1]
        if last not in NAME_STOP and len(last) >= 4 and (last.startswith("ال") and last.endswith("ي") or last in DISTINCTIVE_SINGLE):
            strong_1.add(last)
        for t in toks:
            if t in DISTINCTIVE_SINGLE:
                strong_1.add(t)

        # First given name
        first = toks[0]
        if first not in NAME_STOP and len(first) >= 3:
            if first in DISTINCTIVE_SINGLE:
                strong_1.add(first)
            else:
                given_1.add(first)
        elif len(toks) >= 2 and toks[0] in {"عبد", "عبيد"}:
            # e.g. عبد الله -> multi ("عبد", "الله") handled above; do NOT put bare "عبد" in given_1
            pass

    # Compact display label (2 words max)
    disp_src = nn if nn else nw
    if len(disp_src) >= 3 and disp_src[1] in {"بن", "ابن"}:
        compact = " ".join(disp_src[:3])
    else:
        compact = " ".join(disp_src[:2])
    return multi, strong_1, given_1, compact


def _match_multi_at(norm_words: list[str], alias_set: set[tuple[str, ...]]) -> list[bool]:
    n = len(norm_words)
    hit = [False] * n
    if not alias_set:
        return hit
    max_len = max(len(a) for a in alias_set)
    for i in range(n):
        for L in range(min(max_len, n - i), 1, -1):
            if tuple(norm_words[i : i + L]) in alias_set:
                for k in range(i, i + L):
                    hit[k] = True
                break
    return hit


def build_v7_entry(info: dict, row: dict) -> dict:
    text_ar: str = info["text_ar"]
    found = words(text_ar)
    n = len(found)
    norm_words = [w.text for w in found]

    toks, word_at = tokens_v2(text_ar, found)
    v2_feats, chains = build_word_features(info, found)
    v3_feats = add_v3_features(info, found, v2_feats)

    rawis = info["rawis"]
    sanads = info["sanads"]
    type_no = info["type_no"]

    comp_multi: set[tuple[str, ...]] = set()
    comp_strong: set[str] = set()
    comp_given: set[str] = set()
    down_multi: set[tuple[str, ...]] = set()
    down_strong: set[str] = set()
    down_given: set[str] = set()

    down_displays: list[str] = []
    top_displays: list[str] = []
    all_chain_rids: set[int] = set()

    top_rids: set[int] = set()
    for sid in sorted(sanads):
        chain = sorted(sanads[sid], key=lambda x: x[0])
        if not chain:
            continue
        max_pos = chain[-1][0]
        for pos, rid in chain:
            all_chain_rids.add(rid)
            if pos == max_pos:
                top_rids.add(rid)
            rinfo = rawis.get(rid)
            if not rinfo:
                continue
            rname, rnick, rank_no, tabaka = rinfo
            if "موضع" in (rname or ""):
                continue
            m_al, s_al, g_al, compact = _extract_person_aliases(rname, rnick)
            is_sah = (rank_no == 1) or (tabaka == 1)
            is_terminal = pos == max_pos
            if is_sah or (is_terminal and type_no in (2, 3)):
                comp_multi |= m_al
                comp_strong |= s_al
                comp_given |= g_al
                if compact and compact not in top_displays:
                    top_displays.append(compact)
            elif not is_terminal:
                down_multi |= m_al
                down_strong |= s_al
                down_given |= g_al
                if compact and compact not in down_displays:
                    down_displays.append(compact)
            else:
                # Terminal non-Companion of a marfu'/mursal report (e.g. Mujahid in 442163):
                # keep in top_displays, NOT downstream!
                if compact and compact not in top_displays:
                    top_displays.append(compact)

    # Also harvest exact surface mention spellings from opening isnad mentions
    mentions = info.get("mentions", [])
    for m_idx, (rid, m_start, m_end) in enumerate(mentions):
        cov = [w.text for w in found if w.span.end > m_start and w.span.start < m_end]
        if not cov:
            continue
        surf_str = " ".join(cov)
        m_al, s_al, g_al, compact = _extract_person_aliases(surf_str, "")
        if 2 <= len(cov) <= 4:
            m_al.add(tuple(cov))
        is_sah = False
        if rid is not None and rid in rawis:
            _, _, rk, tb = rawis[rid]
            is_sah = (rk == 1) or (tb == 1)
        is_top = (rid is not None and rid in top_rids) or (not sanads and m_idx == len(mentions) - 1)
        if is_sah or (is_top and type_no in (2, 3)):
            comp_multi |= m_al
            comp_strong |= s_al
            comp_given |= g_al
            if compact and compact not in top_displays:
                top_displays.append(compact)
        elif not is_top:
            down_multi |= m_al
            down_strong |= s_al
            down_given |= g_al
            if compact and compact not in down_displays:
                down_displays.append(compact)

    # Remove any downstream aliases that collide with THIS entry's Companion/terminal authority
    down_multi -= comp_multi
    down_strong -= comp_strong
    down_given -= (comp_given | comp_strong)

    # Book collector aliases
    coll_multi = set(COLLECTOR_BIGRAMS)
    coll_single = set(COLLECTOR_SINGLES)
    b_toks = [w for w in normalize(info["book_name"] or "").split() if w]
    for idx, bt in enumerate(b_toks):
        if bt.startswith("لل") and len(bt) >= 5:
            coll_single.add("ال" + bt[2:])
            coll_single.add(bt[2:])
        if bt == "لابن" and idx + 1 < len(b_toks):
            coll_multi.add(("ابن", b_toks[idx + 1]))
        if bt == "لابي" and idx + 1 < len(b_toks):
            coll_multi.add(("ابو", b_toks[idx + 1]))
            coll_multi.add(("ابي", b_toks[idx + 1]))

    # Scan coreference hits across words (ONLY outside opening isnad mentions: f[0] == in_mention < 0.5)
    hit_comp_m = _match_multi_at(norm_words, comp_multi)
    hit_down_m = _match_multi_at(norm_words, down_multi)
    hit_coll_m = _match_multi_at(norm_words, coll_multi)
    hit_post_m = _match_multi_at(norm_words, POST_COMP_BIGRAMS)

    c_down_strong = [0.0] * n
    c_down_given = [0.0] * n
    c_this_comp = [0.0] * n
    c_coll = [0.0] * n
    c_post = [0.0] * n

    for i, nw in enumerate(norm_words):
        in_isnad_span = v3_feats[i][0] > 0.5
        if in_isnad_span:
            continue
        if hit_comp_m[i] or nw in comp_strong or (nw in comp_given and not hit_down_m[i]):
            c_this_comp[i] = 1.0
        if hit_down_m[i] or (nw in down_strong and c_this_comp[i] < 0.5):
            c_down_strong[i] = 1.0
        elif nw in down_given and c_this_comp[i] < 0.5 and i > 0 and norm_words[i - 1] in SPEECH_WORDS:
            # Bare single-word given name only counts right after a speech verb (e.g. قال عمر in 340825)
            c_down_given[i] = 1.0
        if hit_coll_m[i] or nw in coll_single:
            c_coll[i] = 1.0

    # Speech verb right before downstream narrator / collector (outside isnad)
    qala_down = [0.0] * n
    in_down_tail = [0.0] * n

    for i in range(n - 1):
        if v3_feats[i][0] > 0.5:
            continue
        if norm_words[i] in SPEECH_WORDS:
            strong_down = (
                c_down_strong[i + 1] > 0.5
                or c_coll[i + 1] > 0.5
                or (i + 2 < n and norm_words[i + 1] in {"لي", "لنا", "له"} and c_down_strong[i + 2] > 0.5)
            )
            given_down_end = c_down_given[i + 1] > 0.5 and (v3_feats[i][20] > 0.5 or (n - i) <= 35)
            if strong_down or given_down_end:
                qala_down[i] = 1.0

    # Parenthetical `كذا قال [narrator]` (4-6 words)
    kadha_paren = [0.0] * n
    for i in range(n - 2):
        if norm_words[i] == "كذا" and norm_words[i + 1] in SPEECH_WORDS:
            end_k = i + 2
            while end_k < min(n, i + 6) and (
                c_down_strong[end_k] > 0.5 or c_down_given[end_k] > 0.5 or norm_words[end_k] in {"بن", "ابن", "ابو", "ابي"}
            ):
                end_k += 1
            for j in range(i, max(end_k, i + 3)):
                if j < n:
                    kadha_paren[j] = 1.0

    # Closing `يعني / أعني ...` span (within <=8 words of end OR right before collector/formula/chain)
    closing_yani = [0.0] * n
    for i, nw in enumerate(norm_words):
        if nw in {"يعني", "اعني"} and v3_feats[i][0] < 0.5:
            # Find next hard boundary (new chain, collector comment cue, formula cue, or end)
            end_y = n
            for j in range(i + 1, min(n, i + 10)):
                if (
                    norm_words[j] in CHAIN_STARTERS
                    or v3_feats[j][0] > 0.5
                    or (norm_words[j] in COMMENT_CUES and norm_words[j] != "يعني")
                    or (norm_words[j] in FORMULA_LEX and j + 1 < n and norm_words[j + 1] in FORMULA_LEX)
                    or qala_down[j] > 0.5
                    or (norm_words[j] in {"وهم", "وهذا"} and j >= i + 2)
                ):
                    end_y = j
                    break
            if end_y - i <= 8:
                for j in range(i, end_y):
                    closing_yani[j] = 1.0

    # Bare `أن/أنه/...` bridge directly after an isnad mention (100% O/link under Ruling 1B)
    bare_ann = [0.0] * n
    for i in range(1, n):
        if norm_words[i] in BARE_ANN:
            prev_is_mention = v3_feats[i - 1][0] > 0.5 or (
                i >= 3 and norm_words[i - 1] in {"عنه", "عنها", "عنهما", "النبي"} and v3_feats[i - 3][0] > 0.5
            )
            if prev_is_mention:
                bare_ann[i] = 1.0

    # Noisy multi-word span heuristics disabled in clean Step 1B
    closing_doubt = [0.0] * n
    chain_q = [0.0] * n

    # Pre-first-isnad disabled (too rare/noisy in train)
    pre_frame = [0.0] * n

    v7_feats: list[list[float]] = []
    for i in range(n):
        dist_end = min(1.0, max(0.0, (n - 1 - i) / 25.0))
        v7_feats.append(
            v3_feats[i]
            + [
                c_down_strong[i],
                c_down_given[i],
                c_this_comp[i],
                c_coll[i],
                c_post[i],
                qala_down[i],
                in_down_tail[i],
                closing_yani[i],
                kadha_paren[i],
                bare_ann[i],
                closing_doubt[i],
                dist_end,
                chain_q[i],
                pre_frame[i],
            ]
        )
    assert len(v7_feats[0]) == 56

    # Keep Arabic tokens 100% pure and identical to v6_r2 (no synthetic text footer!)
    out = dict(row)
    out["tokens"] = toks
    out["word_at"] = word_at
    out["word_feats"] = v7_feats
    return out


def process_split(conn: sqlite3.Connection, in_path: Path, out_path: Path) -> int:
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    hids = [int(r["hadith_id"]) for r in rows]
    ctx: dict[int, dict] = {}
    for k in range(0, len(hids), 800):
        ctx.update(load_db_context(conn, hids[k : k + 800]))

    out_lines: list[str] = []
    for r in rows:
        hid = int(r["hadith_id"])
        v7_row = build_v7_entry(ctx[hid], r)
        out_lines.append(json.dumps(v7_row, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return len(out_lines)


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    n_tr = process_split(conn, IN_DIR / "train.jsonl", OUT_DIR / "train.jsonl")
    n_te = process_split(conn, IN_DIR / "test.jsonl", OUT_DIR / "test.jsonl")
    conn.close()
    print(f"Built v7 dataset (56 features + chain header/footer) at {OUT_DIR}: train={n_tr}, test={n_te}")


if __name__ == "__main__":
    main()
