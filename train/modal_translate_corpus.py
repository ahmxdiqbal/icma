"""Full-corpus Classical Arabic -> English translation & IJMES transliteration on Modal
using QCRI/Fanar-2-27B-Instruct with vLLM across 4 parallel A100-80GB GPUs.

Translates / transliterates:
  1. All 20,282 grouped meaning_groups.nass -> concise academic English bundle titles
  2. All 45,054 unique narrator display names (covering all 49,844 rawis) -> full IJMES diacritics
  3. All 425 hadith collections (books) -> full IJMES academic collection titles

Includes deterministic IJMES diacritic upgrading + Arabic-to-Latin consonant-skeleton
validation with automatic Pass-2 strict retry for any consonant-substitution errors.

Usage:
  ./train/.venv/bin/modal run train/modal_translate_corpus.py --shards 4
"""
from __future__ import annotations

import gzip
import json
import re
import sqlite3
import time
import unicodedata
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP = modal.App("icma-translate-corpus")

MODEL_REPO = "QCRI/Fanar-2-27B-Instruct"

hf_vol = modal.Volume.from_name("icma-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("icma-runs", create_if_missing=True)

# Keep byte-for-byte identical to modal_ab_translate.py so Modal reuses the cached image in 0s.
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "transformers>=4.51.0", "huggingface_hub[hf_transfer]")
    .env({
        "HF_HOME": "/hf-cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

TITLE_SYS = (
    "You are an expert scholar of Classical Arabic hadith studies (isnad-cum-matn analysis). "
    "Translate/summarize the given Arabic hadith snippet into a concise, accurate English bundle title "
    "(8 to 20 words) that tells an English reader clearly what the hadith says. "
    "Preserve exact classical legal, ritual, and theological meaning. "
    "Use standard IJMES diacritics (ā, ī, ū, ḥ, ṣ, ḍ, ṭ, ẓ, ʿ, ʾ) for Arabic proper names and technical terms kept in Arabic. "
    "Output ONLY the single-line English title with no quotes, no trailing period, and no Arabic."
)

TITLE_FEWSHOT: list[dict[str, str]] = [
    {"role": "user", "content": "Arabic hadith snippet:\nعن بيع الثمرة حتى يبدو صلاحها"},
    {"role": "assistant", "content": "Prohibition of selling fruit on the tree before its ripeness becomes apparent"},
    {
        "role": "user",
        "content": (
            "Arabic hadith snippet:\n"
            "ويح عمار تقتله الفئة الباغية عمار يدعوهم إلى الله ويدعونه إلى النار"
        ),
    },
    {
        "role": "assistant",
        "content": "Mercy upon ʿAmmār: he will be killed by the rebellious faction while calling them to God",
    },
    {
        "role": "user",
        "content": (
            "Arabic hadith snippet:\n"
            "من أحب أن ينظر إلى عتقاء الله من النار فلينظر إلى المتعلمين ما من متعلم يختلف إلى باب العالم "
            "إلا كتب الله له بكل قدم عبادة سنة وبنى له بكل قدم مدينة في الجنة"
        ),
    },
    {
        "role": "assistant",
        "content": "Students of sacred knowledge are God's freedmen from the Fire, rewarded for every step to a scholar",
    },
]

NARRATOR_BATCH_SYS = (
    "You are an expert in Classical Islamic biographical dictionaries ('ilm al-rijāl). "
    "Transliterate each numbered unvocalized Arabic hadith narrator name into standard academic English "
    "using FULL IJMES diacritics: macrons (ā, ī, ū), dot-under emphatics (ḥ, ṣ, ḍ, ṭ, ẓ), "
    "ʿ for ʿayn (ع), ʾ for medial/final hamza (ء), 'b.' for بن, 'bt.' for بنت, "
    "and accurate short vowels from classical rijāl works. "
    "Preserve every Arabic consonant root faithfully — NEVER substitute a different nisba or add extra lineage words. "
    "For descriptive entries like 'امرأة أبي سعيد الخدري' or 'رجل خدم النبي', translate the descriptive role "
    "concisely ('Wife of Abū Saʿīd al-Khudrī', 'A man who served the Prophet'). "
    "Output ONLY the numbered lines matching the input numbers, one per line."
)

NARRATOR_BATCH_FEWSHOT: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "1. عبادة بن الصامت الأنصاري\n"
            "2. الحسن البصري\n"
            "3. سلمة بن المحبق الهذلي\n"
            "4. عبد الرزاق بن همام الحميري\n"
            "5. عبد الله بن سابور البغوي\n"
            "6. إسحاق بن منصور الكوسج\n"
            "7. محمد بن خازم الأعمى\n"
            "8. سلمى\n"
            "9. عمرو بن عثمان القرشي\n"
            "10. امرأة أبي سعيد الخدري"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "1. ʿUbāda b. al-Ṣāmit al-Anṣārī\n"
            "2. al-Ḥasan al-Baṣrī\n"
            "3. Salama b. al-Muḥabbiq al-Hudhalī\n"
            "4. ʿAbd al-Razzāq b. Hammām al-Ḥimyarī\n"
            "5. ʿAbd Allāh b. Sābūr al-Baghawī\n"
            "6. Isḥāq b. Manṣūr al-Kawsaj\n"
            "7. Muḥammad b. Khāzim al-Aʿmā\n"
            "8. Salmā\n"
            "9. ʿAmr b. ʿUthmān al-Qurashī\n"
            "10. Wife of Abū Saʿīd al-Khudrī"
        ),
    },
]

NARRATOR_STRICT_SINGLE_SYS = (
    "You are an expert in Classical Islamic biographical dictionaries ('ilm al-rijāl). "
    "STRICT CONSONANT-PRESERVING TRANSLITERATION: Transliterate ONLY the exact Arabic narrator name given "
    "word-for-word into academic English with FULL IJMES diacritics (ā, ī, ū, ḥ, ṣ, ḍ, ṭ, ẓ, ʿ, ʾ, 'b.', 'bt.'). "
    "CRITICAL: Every Arabic consonant letter MUST map to its exact Latin equivalent. "
    "Do NOT substitute a more familiar nisba (e.g. البغوي is al-Baghawī, NEVER al-Baghdādī) "
    "and do NOT append parent/tribe names not present in the Arabic text. "
    "Output ONLY the transliterated name on one line."
)

BOOK_BATCH_SYS = (
    "You are an expert in Classical Islamic hadith collections. "
    "Transliterate each numbered Arabic hadith collection title into its standard academic English title "
    "using FULL IJMES diacritics (ā, ī, ū, ḥ, ṣ, ḍ, ṭ, ẓ, ʿ, ʾ). "
    "Preserve every Arabic word root faithfully (e.g. التطفيل is al-Taṭfīl, NEVER Tafṣīl; "
    "تنبيه is Tanbīh, NEVER Tadhkirat). Keep prepositions like 'للبيهقي' as 'li-al-Bayhaqī' or '(al-Bayhaqī)'. "
    "Output ONLY the numbered lines matching the input numbers, one per line."
)

BOOK_BATCH_FEWSHOT: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "1. صحيح البخاري\n"
            "2. المستدرك على الصحيحين\n"
            "3. التطفيل للخطيب البغدادي\n"
            "4. تنبيه الغافلين بأحاديث سيد الأنبياء والمرسلين لسمرقندي\n"
            "5. موطأ مالك رواية يحيى الليثي"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "1. Ṣaḥīḥ al-Bukhārī\n"
            "2. al-Mustadrak ʿalā al-Ṣaḥīḥayn\n"
            "3. al-Taṭfīl li-al-Khaṭīb al-Baghdādī\n"
            "4. Tanbīh al-Ghāfilīn bi-Aḥādīth Sayyid al-Anbiyāʾ wa-al-Mursalīn li-al-Samarqandī\n"
            "5. Muwaṭṭaʾ Mālik (Riwāyat Yaḥyā al-Laythī)"
        ),
    },
]

BOOK_STRICT_SINGLE_SYS = (
    "You are an expert in Classical Islamic hadith collections. "
    "STRICT WORD-BY-WORD IJMES TRANSLITERATION: Transliterate the given Arabic hadith collection title "
    "word-for-word into standard academic IJMES (ā, ī, ū, ḥ, ṣ, ḍ, ṭ, ẓ, ʿ, ʾ). "
    "CRITICAL: Preserve every Arabic consonant root exactly (never substitute a different word like Tafṣīl for Taṭfīl "
    "or Tadhkirat for Tanbīh). Output ONLY the title on a single line."
)


# ---------------------------------------------------------------------------
# Deterministic IJMES Diacritic Upgrader & Consonant-Skeleton Validator
# ---------------------------------------------------------------------------

DESCRIPTIVE_FIRST_WORDS = {
    "امرأة", "رجل", "مولاة", "مولى", "اسم", "موضع",
    "عم", "عمة", "خال", "خالة", "جد", "جدة", "أخو", "أخت", "ابنة",
}


def _clean_line(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
    line = re.sub(r"^\d+[\.\)]\s*", "", line)
    return line.strip("\"'` ")


def _parse_numbered_batch(raw: str, expected_n: int) -> dict[int, str]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    out: dict[int, str] = {}
    for ln in cleaned.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        m = re.match(r"^(\d+)[\.\)\-:]\s*(.+)$", ln)
        if m:
            idx = int(m.group(1)) - 1
            val = m.group(2).strip().strip("\"'` ")
            if 0 <= idx < expected_n and val and idx not in out:
                out[idx] = val
    return out


def upgrade_word_ijmes(ar_w: str, en_w: str) -> str:
    ar_clean = re.sub(r"[\u064b-\u065f\u0670\u0640.,;:!?()\[\]\"«»]", "", ar_w)
    if not ar_clean or not en_w or en_w.lower() in (
        "b.", "bt.", "by", "of", "the", "and", "in", "on", "to", "for", "with", "from",
    ):
        return en_w

    w = re.sub(r"[’‘`]", "'", en_w)
    m_pref = re.match(
        r"^((?:[Ww]a-|[Bb]i-|[Ll]i-|[Ff]a-|[Kk]a-)?(?:[Aa]l-|[Ll]i-|[Bb]i-)?)?(.*)$",
        w,
    )
    assert m_pref is not None
    pref = m_pref.group(1) or ""
    body = m_pref.group(2)

    ar_body = ar_clean
    if ar_body.startswith("لل") and len(ar_body) > 3:
        ar_body = ar_body[2:]
    else:
        ar_body = re.sub(r"^[وبفكل]?ال", "", ar_body)

    if not body or not ar_body:
        return w

    # 1. Initial 'ayn (ع)
    if ar_body.startswith("ع"):
        if body.startswith(("'", "ʾ")):
            body = "ʿ" + body[1:]
        elif not body.startswith("ʿ") and body[0].lower() in "aeiouvāīū":
            body = "ʿ" + body

    # 2. Internal/final apostrophes -> ʿ or ʾ when unambiguous
    if "'" in body:
        rest_ar = ar_body[1:] if ar_body.startswith("ع") else ar_body
        has_ayn = "ع" in rest_ar
        has_hamza = any(c in rest_ar for c in "ءأإؤئآ")
        if has_ayn and not has_hamza:
            body = body.replace("'", "ʿ")
        elif has_hamza and not has_ayn:
            body = body.replace("'", "ʾ")

    def upgrade_char(
        s: str,
        lower_src: str,
        lower_dst: str,
        upper_dst: str,
        *,
        skip_final_ah: bool = False,
        skip_final_t: bool = False,
    ) -> str:
        chars = list(s)
        n = len(chars)
        for i, ch in enumerate(chars):
            if ch.lower() != lower_src:
                continue
            prev_c = chars[i - 1].lower() if i > 0 else ""
            next_c = chars[i + 1].lower() if i + 1 < n else ""
            if lower_src == "h":
                if (
                    (prev_c == "k" and "خ" in ar_body)
                    or (prev_c == "s" and "ش" in ar_body)
                    or (prev_c == "t" and "ث" in ar_body)
                    or (prev_c == "d" and "ذ" in ar_body)
                    or (prev_c == "g" and "غ" in ar_body)
                    or prev_c == "c"
                ):
                    continue
                if skip_final_ah and i == n - 1 and prev_c in ("a", "ā"):
                    continue
            elif lower_src == "s" and next_c == "h" and "ش" in ar_body:
                continue
            elif lower_src == "t":
                if next_c == "h" and "ث" in ar_body:
                    continue
                if skip_final_t and i == n - 1:
                    continue
            elif lower_src == "d" and next_c == "h" and "ذ" in ar_body:
                continue
            chars[i] = upper_dst if ch.isupper() else lower_dst
        return "".join(chars)

    if "ح" in ar_body and "ه" not in ar_body:
        body = upgrade_char(body, "h", "ḥ", "Ḥ", skip_final_ah=ar_body.endswith("ة"))
    if "ص" in ar_body and "س" not in ar_body:
        body = upgrade_char(body, "s", "ṣ", "Ṣ")
    if "ط" in ar_body and "ت" not in ar_body:
        body = upgrade_char(body, "t", "ṭ", "Ṭ", skip_final_t=ar_body.endswith("ة"))
    if "ض" in ar_body and "د" not in ar_body:
        body = upgrade_char(body, "d", "ḍ", "Ḍ")
    if "ظ" in ar_body and "ز" not in ar_body:
        body = upgrade_char(body, "z", "ẓ", "Ẓ")

    if ar_body.endswith("ي") and len(body) >= 3 and body.endswith("i"):
        body = body[:-1] + "ī"

    if ar_clean == "الله" and "Allah" in body:
        body = body.replace("Allah", "Allāh")

    return pref + body


def enforce_ijmes(ar: str, en: str) -> str:
    en_norm = (
        en.replace("Abdullah", "ʿAbd Allāh")
        .replace("Ubaydullah", "ʿUbayd Allāh")
    )
    ar_toks = ar.split()
    en_toks = en_norm.split()
    if len(ar_toks) == len(en_toks):
        return " ".join(upgrade_word_ijmes(aw, ew) for aw, ew in zip(ar_toks, en_toks, strict=True))
    return en_norm


def _ar_word_variants(w: str) -> set[str]:
    w = re.sub(r"[\u064b-\u065f\u0670\u0640.,;:!?()\[\]\"«»]", "", w)
    if not w or w in ("في", "من", "عن", "على", "إلى", "الى", "مع", "أو", "او", "و", "ثم", "جزء"):
        return {""}
    if w in ("بن", "ابن", "لابن"):
        return {"bn"}
    if w == "بنت":
        return {"bnt"}
    if w in ("أبو", "أبي", "أبا", "ابو", "ابي", "ابا", "لأبي", "بأبي"):
        return {"b"}
    if w in ("الله", "بالله", "لله"):
        return {"lh"}
    if w.startswith("لل") and len(w) > 3:
        w = w[2:]
    else:
        w = re.sub(r"^[وبفكل]?ال", "", w)
        if w.startswith(("لعبد", "بأحاديث", "لسمرقندي", "برواية", "لأبي", "لابن")):
            w = w[1:]
    has_ta_marbuta = w.endswith("ة")
    has_final_ha = w.endswith("ه") and len(w) >= 3
    base_w = w[:-1] if has_ta_marbuta else w

    cmap = {
        "ب": "b", "ت": "t", "ط": "t", "ث": "th", "ج": "j",
        "ح": "h", "ه": "h", "خ": "kh", "د": "d", "ض": "d",
        "ذ": "dh", "ر": "r", "ز": "z", "ظ": "z",
        "س": "s", "ص": "s", "ش": "sh", "غ": "gh",
        "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    }

    def collapse(s: str) -> str:
        out: list[str] = []
        for ch in s:
            if not out or out[-1] != ch:
                out.append(ch)
        return "".join(out)

    raw = collapse("".join(cmap.get(ch, "") for ch in base_w))
    variants = {raw}
    if has_ta_marbuta:
        variants.add(collapse(raw + "t"))
    if has_final_ha and raw.endswith("h"):
        variants.add(raw[:-1])
    return variants


def _en_word_skel(w: str) -> str:
    w_nfkd = "".join(c for c in unicodedata.normalize("NFKD", w) if not unicodedata.combining(c))
    w_clean = re.sub(r"[ʿʾ'’‘`.,;:!?()\[\]\"]", "", w_nfkd).lower()
    if not w_clean or w_clean in (
        "by", "of", "the", "and", "in", "on", "to", "for", "with", "from", "part", "juz",
        "li", "bi", "wa", "fi", "ala", "an", "min", "ila",
    ):
        return ""
    if w_clean in ("b", "ibn", "bin"):
        return "bn"
    if w_clean in ("bt", "bint"):
        return "bnt"
    if w_clean in ("abu", "abi", "aba"):
        return "b"
    if w_clean in ("allah", "allahi", "llah"):
        return "lh"
    if w_clean == "abdullah":
        return "bdlh"
    w_clean = re.sub(r"^(?:wa|bi|li|fa|ka)-", "", w_clean)
    w_clean = re.sub(r"^(?:al|[tdsnrzl]|sh|th|dh)-", "", w_clean)
    w_clean = w_clean.replace("-", "")
    if w_clean in ("allah", "allahi", "llah"):
        return "lh"
    if len(w_clean) > 3 and w_clean.endswith("ah") and w_clean not in ("allah",):
        w_clean = w_clean[:-1]
    allowed = set("btjhkdrzsfqklmng")
    s = w_clean.replace("ch", "sh").replace("p", "b").replace("v", "f").replace("c", "k")
    out: list[str] = []
    for ch in s:
        if ch in allowed and (not out or out[-1] != ch):
            out.append(ch)
    return "".join(out)


def skeleton_matches(ar: str, en: str) -> bool:
    if not en or any("\u0600" <= ch <= "\u06ff" for ch in en):
        return False
    parts = ar.split()
    if parts and parts[0] in DESCRIPTIVE_FIRST_WORDS:
        return True

    en_base = re.sub(r"\([^)]*\)", "", en)
    en_s: list[str] = []
    for ch in "".join(_en_word_skel(w) for w in en_base.split() if w):
        if not en_s or en_s[-1] != ch:
            en_s.append(ch)
    en_str = "".join(en_s)
    if not en_str:
        return False

    ar_sets = [_ar_word_variants(w) for w in parts if w]
    candidates = {""}
    for vs in ar_sets:
        nxt: set[str] = set()
        for prefix in candidates:
            for v in vs:
                comb = prefix + v
                if prefix and v and prefix[-1] == v[0]:
                    comb = prefix + v[1:]
                nxt.add(comb)
        # Bound candidate explosion on very long strings
        if len(nxt) > 256:
            nxt = set(sorted(nxt)[:256])
        candidates = nxt

    return en_str in candidates


# ---------------------------------------------------------------------------
# Modal GPU Worker
# ---------------------------------------------------------------------------


@APP.function(
    image=IMAGE,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/hf-cache": hf_vol, "/runs": runs_vol},
)
def run_translation_shard(
    shard_idx: int,
    groups_slice: list[tuple[int, str]],
    narrator_names_slice: list[str],
    books_slice: list[tuple[int, str, str]],
) -> dict:
    from vllm import LLM, SamplingParams

    t0 = time.time()
    print(
        f"[shard {shard_idx}] Loading {MODEL_REPO} in vLLM "
        f"(groups={len(groups_slice)}, narrators={len(narrator_names_slice)}, books={len(books_slice)})...",
        flush=True,
    )
    llm = LLM(
        model=MODEL_REPO,
        max_model_len=4096,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    load_sec = round(time.time() - t0, 2)
    print(f"[shard {shard_idx}] Model loaded in {load_sec}s.", flush=True)

    chat_kwargs = {"chat_template_kwargs": {"no_thinking": True}}

    # ------------------------------------------------------------------
    # 1. Collection titles (books_slice, only non-empty on shard 0)
    # ------------------------------------------------------------------
    books_out: dict[str, str] = {}
    books_retried = 0
    if books_slice:
        t_b0 = time.time()
        batch_size = 10
        book_batches = [books_slice[i : i + batch_size] for i in range(0, len(books_slice), batch_size)]
        book_convs = []
        for batch in book_batches:
            lines = "\n".join(f"{j + 1}. {name}" for j, (_, name, _) in enumerate(batch))
            book_convs.append([
                {"role": "system", "content": BOOK_BATCH_SYS},
                *BOOK_BATCH_FEWSHOT,
                {"role": "user", "content": lines},
            ])
        sp_books = SamplingParams(temperature=0.0, max_tokens=640)
        raw_book_outs = llm.chat(book_convs, sp_books, **chat_kwargs)

        retry_books: list[tuple[int, str, str]] = []
        for batch, out_obj in zip(book_batches, raw_book_outs, strict=True):
            parsed = _parse_numbered_batch(out_obj.outputs[0].text, len(batch))
            for j, (bid, name, author) in enumerate(batch):
                cand = parsed.get(j, "")
                if cand:
                    cand = enforce_ijmes(name, cand)
                if cand and skeleton_matches(name, cand):
                    books_out[str(bid)] = cand
                else:
                    retry_books.append((bid, name, author))

        if retry_books:
            books_retried = len(retry_books)
            print(f"[shard {shard_idx}] Strict Pass-2 retry on {books_retried}/{len(books_slice)} books...", flush=True)
            retry_convs = [
                [
                    {"role": "system", "content": BOOK_STRICT_SINGLE_SYS},
                    {"role": "user", "content": f"Arabic collection title: {name}"},
                ]
                for (_, name, _) in retry_books
            ]
            sp_single = SamplingParams(temperature=0.0, max_tokens=128)
            retry_outs = llm.chat(retry_convs, sp_single, **chat_kwargs)
            for (bid, name, _), out_obj in zip(retry_books, retry_outs, strict=True):
                cand = enforce_ijmes(name, _clean_line(out_obj.outputs[0].text))
                books_out[str(bid)] = cand or name

        print(
            f"[shard {shard_idx}] Books done: {len(books_out)} in {time.time() - t_b0:.1f}s "
            f"(retried={books_retried})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Narrator display names (batched 10/prompt + Pass 2 strict retry)
    # ------------------------------------------------------------------
    narrators_out: dict[str, str] = {}
    narrators_retried = 0
    narrators_skel_after_retry = 0
    if narrator_names_slice:
        t_n0 = time.time()
        n_batch_size = 10
        n_batches = [
            narrator_names_slice[i : i + n_batch_size]
            for i in range(0, len(narrator_names_slice), n_batch_size)
        ]
        n_convs = []
        for batch in n_batches:
            lines = "\n".join(f"{j + 1}. {ar}" for j, ar in enumerate(batch))
            n_convs.append([
                {"role": "system", "content": NARRATOR_BATCH_SYS},
                *NARRATOR_BATCH_FEWSHOT,
                {"role": "user", "content": lines},
            ])

        sp_narr = SamplingParams(temperature=0.0, max_tokens=420)
        raw_n_outs = llm.chat(n_convs, sp_narr, **chat_kwargs)

        retry_names: list[str] = []
        for batch, out_obj in zip(n_batches, raw_n_outs, strict=True):
            parsed = _parse_numbered_batch(out_obj.outputs[0].text, len(batch))
            for j, ar_name in enumerate(batch):
                cand = parsed.get(j, "")
                if cand:
                    cand = enforce_ijmes(ar_name, cand)
                if cand and skeleton_matches(ar_name, cand):
                    narrators_out[ar_name] = cand
                else:
                    retry_names.append(ar_name)
                    if cand:
                        # Keep Pass 1 as fallback in case Pass 2 returns empty
                        narrators_out[ar_name] = cand

        if retry_names:
            narrators_retried = len(retry_names)
            print(
                f"[shard {shard_idx}] Strict Pass-2 retry on {narrators_retried}/{len(narrator_names_slice)} "
                f"narrator names...",
                flush=True,
            )
            r_convs = [
                [
                    {"role": "system", "content": NARRATOR_STRICT_SINGLE_SYS},
                    {"role": "user", "content": f"Arabic narrator name: {ar_name}"},
                ]
                for ar_name in retry_names
            ]
            sp_single_n = SamplingParams(temperature=0.0, max_tokens=96)
            r_outs = llm.chat(r_convs, sp_single_n, **chat_kwargs)
            for ar_name, out_obj in zip(retry_names, r_outs, strict=True):
                cand2 = enforce_ijmes(ar_name, _clean_line(out_obj.outputs[0].text))
                if cand2 and skeleton_matches(ar_name, cand2):
                    narrators_out[ar_name] = cand2
                    narrators_skel_after_retry += 1
                elif cand2 and not any("\u0600" <= ch <= "\u06ff" for ch in cand2):
                    narrators_out[ar_name] = cand2
                elif ar_name not in narrators_out:
                    narrators_out[ar_name] = ar_name

        dt_n = time.time() - t_n0
        print(
            f"[shard {shard_idx}] Narrators done: {len(narrators_out)} in {dt_n:.1f}s "
            f"({len(narrators_out)/max(dt_n,0.01):.1f} names/s, retried={narrators_retried}, "
            f"fixed_on_retry={narrators_skel_after_retry})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Bundle titles (1-per-prompt with prefix caching, max_tokens=80)
    # ------------------------------------------------------------------
    titles_out: dict[str, str] = {}
    titles_retried = 0
    if groups_slice:
        t_g0 = time.time()
        g_convs = [
            [
                {"role": "system", "content": TITLE_SYS},
                *TITLE_FEWSHOT,
                {"role": "user", "content": f"Arabic hadith snippet:\n{nass}"},
            ]
            for (_, nass) in groups_slice
        ]
        sp_title = SamplingParams(temperature=0.0, max_tokens=80)
        raw_g_outs = llm.chat(g_convs, sp_title, **chat_kwargs)

        retry_groups: list[tuple[int, str]] = []
        for (gid, nass), out_obj in zip(groups_slice, raw_g_outs, strict=True):
            en_title = _clean_line(out_obj.outputs[0].text).rstrip(".")
            if en_title and len(en_title) >= 4 and not any("\u0600" <= ch <= "\u06ff" for ch in en_title):
                titles_out[str(gid)] = en_title
            else:
                retry_groups.append((gid, nass))

        if retry_groups:
            titles_retried = len(retry_groups)
            print(f"[shard {shard_idx}] Retrying {titles_retried} bundle titles...", flush=True)
            rg_convs = [
                [
                    {
                        "role": "system",
                        "content": (
                            "Translate this Classical Arabic hadith snippet into a clear 8-20 word English title. "
                            "Output ONLY English text on one line, with zero Arabic characters."
                        ),
                    },
                    {"role": "user", "content": nass},
                ]
                for (_, nass) in retry_groups
            ]
            rg_outs = llm.chat(rg_convs, SamplingParams(temperature=0.1, max_tokens=96), **chat_kwargs)
            for (gid, _), out_obj in zip(retry_groups, rg_outs, strict=True):
                en_title = _clean_line(out_obj.outputs[0].text).rstrip(".")
                en_title = re.sub(r"[\u0600-\u06ff]+", "", en_title).strip(" -–—:;,.()")
                titles_out[str(gid)] = en_title or f"Hadith bundle {gid}"

        dt_g = time.time() - t_g0
        print(
            f"[shard {shard_idx}] Titles done: {len(titles_out)} in {dt_g:.1f}s "
            f"({len(titles_out)/max(dt_g,0.01):.1f} titles/s, retried={titles_retried})",
            flush=True,
        )

    payload = {
        "shard_idx": shard_idx,
        "load_sec": load_sec,
        "total_sec": round(time.time() - t0, 2),
        "stats": {
            "books": len(books_out),
            "books_retried": books_retried,
            "narrators": len(narrators_out),
            "narrators_retried": narrators_retried,
            "narrators_fixed_on_retry": narrators_skel_after_retry,
            "titles": len(titles_out),
            "titles_retried": titles_retried,
        },
        "books": books_out,
        "narrators": narrators_out,
        "titles": titles_out,
    }

    ckpt_dir = Path("/runs/corpus_en_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / f"shard_{shard_idx}.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    runs_vol.commit()
    print(f"[shard {shard_idx}] Checkpointed to /runs/corpus_en_v1/shard_{shard_idx}.json", flush=True)
    return payload


@APP.local_entrypoint()
def main(shards: int = 4, resume: bool = True) -> None:
    t0 = time.time()
    db_path = ROOT / "data" / "raw" / "hadith-kg" / "hadith-kg.db"
    out_dir = ROOT / "data" / "work" / "corpus_en"
    out_dir.mkdir(parents=True, exist_ok=True)

    sq = sqlite3.connect(f"file:{db_path}?immutable=1", uri=True)
    try:
        groups: list[tuple[int, str]] = [
            (int(gid), " ".join(str(nass).split())[:260])
            for gid, nass in sq.execute(
                """SELECT mg.id, mg.nass
                   FROM meaning_groups mg
                   WHERE mg.id IN (
                     SELECT DISTINCT h.group_id
                     FROM hadiths h
                     JOIN sanads s ON s.hadith_id = h.id
                     WHERE h.group_id IS NOT NULL AND h.group_id > 0
                   )
                   ORDER BY mg.id"""
            )
        ]

        rawi_rows: list[tuple[int, str]] = [
            (int(rid), str(disp))
            for rid, disp in sq.execute(
                "SELECT id, COALESCE(NULLIF(TRIM(nickname), ''), name) FROM rawis ORDER BY id"
            )
            if disp and str(disp).strip()
        ]
        unique_display_names = sorted({disp for _, disp in rawi_rows})

        book_rows: list[tuple[int, str, str]] = [
            (int(bid), str(name).strip(), str(author or "").strip())
            for bid, name, author in sq.execute("SELECT id, name, author_name FROM books ORDER BY id")
        ]
    finally:
        sq.close()

    print(
        f"Loaded corpus inputs from SQLite: "
        f"{len(groups):,} groups, {len(unique_display_names):,} unique narrator display names "
        f"({len(rawi_rows):,} rawis), {len(book_rows):,} collections.",
        flush=True,
    )

    shard_Results: dict[int, dict] = {}
    todo_calls: list[tuple[int, list[tuple[int, str]], list[str], list[tuple[int, str, str]]]] = []

    for i in range(shards):
        local_ckpt = out_dir / f"shard_{i}.json"
        if resume and local_ckpt.exists():
            cached = json.loads(local_ckpt.read_text(encoding="utf-8"))
            shard_Results[i] = cached
            print(f"Loaded cached shard {i} from {local_ckpt}: {cached['stats']}", flush=True)
            continue
        g_slice = groups[i::shards]
        n_slice = unique_display_names[i::shards]
        b_slice = book_rows if i == 0 else []
        todo_calls.append((i, g_slice, n_slice, b_slice))

    if todo_calls:
        print(f"Launching {len(todo_calls)} parallel A100-80GB Modal shards for {MODEL_REPO}...", flush=True)
        for res in run_translation_shard.starmap(todo_calls):
            idx = int(res["shard_idx"])
            shard_Results[idx] = res
            (out_dir / f"shard_{idx}.json").write_text(
                json.dumps(res, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"Saved shard {idx}: {res['stats']} ({res['total_sec']}s)", flush=True)

    # Merge all shards
    group_titles_en: dict[str, str] = {}
    display_names_en: dict[str, str] = {}
    books_en: dict[str, str] = {}

    for i in sorted(shard_Results):
        s = shard_Results[i]
        group_titles_en.update(s["titles"])
        display_names_en.update(s["narrators"])
        books_en.update(s["books"])

    narrators_en: dict[str, str] = {
        str(rid): display_names_en.get(disp, disp)
        for rid, disp in rawi_rows
    }
    books_by_ar: dict[str, str] = {
        ar_name: books_en.get(str(bid), ar_name)
        for bid, ar_name, _ in book_rows
    }

    (out_dir / "group_titles_en.json").write_text(
        json.dumps(group_titles_en, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "display_names_en.json").write_text(
        json.dumps(display_names_en, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "narrators_en.json").write_text(
        json.dumps(narrators_en, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "books_en.json").write_text(
        json.dumps(books_en, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "books_by_ar.json").write_text(
        json.dumps(books_by_ar, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    web_dict_path = ROOT / "web" / "data" / "en-dict.json.gz"
    web_dict_path.parent.mkdir(parents=True, exist_ok=True)
    compact_web_json = json.dumps(
        {
            "narrators": narrators_en,
            "books": books_en,
            "booksByAr": books_by_ar,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    web_dict_gz = gzip.compress(compact_web_json, compresslevel=9)
    web_dict_path.write_bytes(web_dict_gz)

    print(
        f"\nAll shards merged in {time.time() - t0:.1f}s:\n"
        f"  group_titles_en : {len(group_titles_en):,} / {len(groups):,}\n"
        f"  display_names_en: {len(display_names_en):,} / {len(unique_display_names):,}\n"
        f"  narrators_en    : {len(narrators_en):,} / {len(rawi_rows):,}\n"
        f"  books_en        : {len(books_en):,} / {len(book_rows):,}\n"
        f"  web/data/en-dict.json.gz: {len(web_dict_gz) / 1024:.1f} KB "
        f"(raw {len(compact_web_json) / 1024:.1f} KB)",
        flush=True,
    )
