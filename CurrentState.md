# Current state

The project's memory between sessions: the goal, the decisions made, what exists, results, open
decisions and next steps. `CLAUDE.md` imports this file, so every session starts with it. The rules
for keeping it current are in `CLAUDE.md`. `AGENTS.md` points Antigravity and other agents to both.

Last updated: 2026-12-20 (Translated all 20,282 bundle titles, 49,844 narrator names, and 425 collection titles on 4 Modal A100-80GB GPUs with `QCRI/Fanar-2-27B-Instruct` + IJMES diacritics & consonant-skeleton validation; populated Neon Postgres with English titles, convergence point names, and diacritic-insensitive trigram search in 344 MB; built instant `English | العربية` mode across sidebar, search, overview, collection titles, and diagram cards; built zero-dependency 19.2 KB gzipped Rust/WebAssembly Sugiyama DAG layout engine).

## Goal

A hadith ICMA app over a very large multi-collection corpus with full chains. Users browse groups of
hadiths, open a **bundle** to inspect its merged chains diagram and its separated **matn list**, and
(later) run specialist local models for the ICMA steps.

Milestone 1 is one hadith end to end: ʿUbāda b. al-Ṣāmit, "خذوا عني", compared against Pavlovitch,
*JAIS* 11 (2011) (`eval/gold/ubada-pavlovitch-2011.*`).

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-10-11 | Milestone 1 is one well-studied hadith end to end before scaling. | Prove the pipeline first. |
| 2026-10-11 | Train on rented cloud GPUs, open-weight models, LoRA / small encoders. | Full control over the weights. |
| 2026-10-11 | English interface. Hadith shown in Arabic with English translations (machine translations marked). | Most hadith outside the six books have no published translation. |
| 2026-10-11 | Research and free use only, never commercial. | Ahmed's choice; keeps non-commercial sources usable. |
| 2026-10-11 | hadith-kg (CC BY 4.0) is the data backbone. Shamela's official database download (`dev.shamela.ws`, 13.3 GB) comes later for authoritative text. Never bulk-scrape shamela.ws or turath.io. | Licence and site terms. |
| 2026-10-11 | Vercel hosts the UI and thin server/API only. Ingestion and training run elsewhere (Mac / Modal). | Vercel limits. |
| 2026-10-11 | Code computes structure: the bundle, common link candidates, key figures, dives, single strands. Models make the judgements. | Structure can be checked; judgement cannot. |
| 2026-10-17 | Disputed ʿUbāda chain corrections settled by independent reviewers + Claude adjudication (`corrections/review/decision.md`, 26 applied fixes in `corrections/hadith-kg.json`). | Ahmed asked for this. |
| 2026-10-18 | ICMA is a pipeline of separate steps; deterministic code where possible, small specialist model per step where needed. | Small models do one narrow job well and each step can be checked independently. |
| 2026-10-18 | Chain counts come from `hadith-kg` (`sanads`), never from a model. Wording per chain follows `docs/chain-wording.md`: only مثله (`same`) lets a chain take another chain's words; paraphrases never count as the same wording. | Definitive counts; strict rules. |
| 2026-10-18 | Words used with Ahmed follow `GLOSSARY.md` and `learning/KNOWN.md` (rules in `CLAUDE.md`). | Ahmed is learning ICMA. |
| 2026-10-20 | This file is the single record of project state. | Context must survive any new session or machine. |
| 2026-10-20 | Train a small word tagger for matn extraction on 2,000 blind-labelled entries (`labels/segments/`). | `hadith-kg`'s built-in matn spans are only exact on 38% of entries. |
| 2026-11-08 | Four labelling rulings settled by Ahmed (`docs/segment-labels.md`): رأيت starts matn; addressee of Prophet is `link`; post-hadith remark by narrator after Companion is `comment`; question answered with chain is `chain`. | Consistent training signal. |
| 2026-12-14 | Rolled back Nov-9 scene-setting rules (opening stories / student questions stay `matn`) and settled 4 more rulings (`1B`: bare `أن/أنه/...` -> `link`; `2A`: closing `يعني` gloss -> `comment`; `3A`: separate closing reports -> `comment`; `4A`: session note -> `comment`, chain note stays `chain`). | Audited 300-entry test set (`eval/test_scorecard_audit_2026-12-14.md`). |
| 2026-12-20 | Stage 1 (`camelbert-ca-v6-student` + `analysis/wording.py`) wired into `pipeline/` for matn extraction. | Runs locally in ~7s for $0, fixes 53/98 ʿUbāda entries, keeps `pipeline/.venv` free of PyTorch via `analysis/tagger.py`. |
| 2026-12-20 | Pared codebase back to the core bundle explorer + Stage 1 matn pipeline: cut review UI, sign-in/auth, OpenRouter LLM harness, and 27 dead experiment/setup scripts. Kept Neon Postgres plumbing (`web/src/lib/db.ts`, `pipeline/src/icma/db.py`). | Eliminate premature code and focus on browsing groups of hadiths → bundle diagram + separated matn list, backed by Postgres later. |
| 2026-12-20 | Chose `QCRI/Fanar-2-27B-Instruct` (vLLM on Modal A100-80GB, `no_thinking: True`) + deterministic IJMES diacritic upgrader + consonant-skeleton retry for full-corpus English bundle titles, narrator names, and collection titles (`English | العربية` toggle, keeping leaf matns & full entries in Arabic). | Won 90% vs 70% over `Qwen3-30B-A3B` on a 100-item Classical Arabic benchmark; compact 480 KB `en-dict.json.gz` avoids duplicating 310 MB of `payload_gz` in Neon. |
| standing | Commit and push only when Ahmed asks. | |

## What exists

### Data

- `hadith-kg` SQLite at `data/raw/hadith-kg/hadith-kg.db` (1.6 GB, git-ignored; open read-only with
  `file:<path>?immutable=1`). Holds 715,790 entries, 20,745 meaning groups, 403,368 Prophetic
  entries with chains (96,163 multi-chain).
- Known dataset limits: `matn_start`/`matn_end` cut off matn openings on ~62% of entries (now fixed
  by our `v6` tagger); 85K chains miss their collector; 908 Musnad chains credit Aḥmad with his son
  ʿAbd Allāh's additions; ~10.5K implausible teacher/student links; namesake errors; gap
  pseudo-narrators (ids 30000–30002, 1131); 31 unchecked chain error notes in
  `corrections/proposed/labelling-reports-2026-11-08.md`.
- Corrections: `corrections/hadith-kg.json` (26 applied fixes to ʿUbāda chains).
- Labels & gold sets: `labels/segments/batch-001..080.json` (2,000 word-labelled entries),
  `eval/gold/chain-wording/` (7 chain-wording gold files), `eval/gold/ubada-pavlovitch-2011.*`.
- Shamela is not downloaded yet.

### Pipeline (`pipeline/`, Python 3.13 in `.venv`, single dependency: `psycopg`)

- **Core ingestion & bundle:** `sources/hadith_kg.py`, `models.py`, `arabic.py`, `corrections.py`,
  `bundle.py` (bundle structure, common link candidates, key figures, convergence point, dives,
  single strands), `export.py` (`docs/tradition-package.md`).
- **Stage 1 matn extraction (`analysis/`):**
  - `analysis/tagger.py`: subprocess bridge to `train/predict_ensemble.py` (`camelbert-ca-v6-student`
    by default) with local JSONL caching (`tagger-predictions.jsonl`) and `apply_matn_spans`.
  - `analysis/wording.py` + `analysis/wording_vocab.py`: implements `docs/chain-wording.md`; uses
    optional `matn_spans` from the `v6` tagger for matn boundaries while aligning chains, formulas
    (`مثله`, `نحوه`, `بمعناه`), `واللفظ لفلان`, and per-narrator differences.
  - `analysis/variants.py`: `wording_chain_texts` + `group_variants` (groups chains with identical
    normalized matn).
  - `segments.py` (word tokenization/validation) and `wording_eval.py` (`score-wording` benchmark).
- **Database, English metadata & bulk uploader (`db.py`, `bulk_upload.py`, `apply_english.py`, `ijmes.py`):**
  `migrate` runner over `db/migrations/` (`0005_bundles.sql` creates `bundles` with `payload_gz bytea`;
  `0006_bundles_english.sql` adds `suggested_cl_en` and diacritic-folded `search_norm` with `pg_trgm`
  GIN index `bundles_search_norm_trgm`), `upsert_bundle`, multi-row `upsert_bundle_rows`, 10-core
  parallel `upload_corpus` (uploading all 20,282 bundles in 3m 59s), and `apply_english` (populates
  all 20,282 English titles, 8,013 English convergence points, and `search_norm` in ~20s without
  rewriting `payload_gz`).
- **CLI** (`python -m icma.cli`): `export`, `extract-matns`, `score-wording`, `migrate`, `upload`,
  `upload-corpus`, `apply-english`.
- **Checks:** 102 tests pass (2 Postgres tests skip without `ICMA_TEST_DATABASE_URL`), `ruff` and
  `mypy --strict` clean.

### Training (`train/`, its own `.venv`: torch 2.15.0, transformers 5.22.2)

- **Runtime (`v6` inference & corpus translation, 6 files):** `predict_ensemble.py` (defaulting to
  `data/tagger/v6_r2/runs/camelbert-ca-v6-student`), `modal_tag_corpus_v6.py` (16-shard Modal L4
  tagger across all 403,367 grouped entries -> `data/tagger/v6_r2/corpus-v6-matns.jsonl.gz`,
  3.85 MB), `modal_translate_corpus.py` (4-shard Modal A100-80GB `QCRI/Fanar-2-27B-Instruct`
  translation/IJMES transliteration across all 20,282 groups, 49,844 `rawis`, and 425 collections ->
  `data/work/corpus_en/` + `web/data/en-dict.json.gz`, 480 KB), `tagger_v2.py` (42 DB features +
  BiGRU + exact CRF), `prepare_v2_data.py`, `prepare_v3_data.py`.
- **`v6` Training & Distillation (4 files):** `modal_train_v6.py`, `prepare_distill_pool.py`,
  `distill_v6_worker.py`, `modal_distill_v6.py`.
- **Local checkpoints under `data/tagger/` (git-ignored, 11 GB across 5 kept runs):**
  - Default Student: `data/tagger/v6_r2/runs/camelbert-ca-v6-student` (422 MB, 1 model)
  - 5-fold Teacher: `data/tagger/v6_r2/runs/camelbert-ca-v6-biomatn` (2.1 GB, 5 folds)
  - Optional kept runs: `aramodernbert-v6-biomatn`, `v5_locked` (`camelbert-ca-v5`,
    `aramodernbert-v5`). Cloud copies also exist in Modal volume `icma-runs`.
- **Checks:** 1 CRF test passes (`train/.venv/bin/pytest -q`).

### Web (`web/`, Next.js 16.4, React 19.3, pnpm, Node 22)

- Open bilingual bundle explorer (`/` and `/t/[id]`): instant **`English | العربية`** header toggle
  (`components/language-provider.tsx`, defaulting to English), persistent left-hand bundle sidebar
  with live diacritic-insensitive `/api/bundles` search + pagination across all 20,282 bundles
  (`components/bundle-sidebar.tsx`, matching plain ASCII like `"ubada"` or `"hasan basri"` as well as
  IJMES diacritics and Arabic), and 2-mode vertical bundle viewer with compact square narrator cards
  (`108×84 px` in English, `92×84 px` in Arabic: 2-line name + death year, zero Arabic on canvas in
  English mode) in `DAG` and `Tidy Tree` (`lib/bundle-views.ts`). Per-bundle English IJMES narrator
  and collection slices are served inline on SSR from `web/data/en-dict.json.gz` (`lib/en-dict.server.ts`,
  `480 KB` covering all 49,844 narrators and 425 collections) and streamed zero-copy over `/api/en-dict`
  for >250-entry mega-bundles. Clicking any **leaf** card shows its **Recorded leaf matn(s)**
  (`components/tradition/node-panel.tsx`), while clicking an **intermediate** narrator card notes
  that intermediate matns await Step 2 attribution.
- **Rust → WebAssembly DAG layout engine (`web/wasm-dag/`, `lib/wasm-dag.ts`):** zero-dependency
  Rust Sugiyama layered DAG solver compiled to `wasm32-unknown-unknown` (`19.2 KB` gzipped, 28×
  smaller than `elkjs`) running off-thread inside a persistent inline-Blob Web Worker (`2.2 ms`
  warm layout on 240-node ʿUbāda; 5 Rust unit tests).
- Performance & data loading (`lib/bundle-store.ts`, `lib/view.ts`, `app/api/bundles/[id]/route.ts`,
  `web/vercel.json` pinned to `iad1`): callback-based Postgres lookup (`queryOrNull` with 15s
  offline backoff), native C++ `gunzipSync` + `JSON.parse` on trusted `payload_gz` rows, zero-copy
  `Content-Encoding: gzip` streaming over `/api/bundles/[id]` for >250-entry mega-bundles (up to
  2,159 chains), lazy-mounted windowed `Matns` & `Full entries` tabs, and hover-isolated React Flow
  nodes. Falls back cleanly to `web/data/traditions/*.json` offline.
- **Checks:** `cargo test` (5/5 in `web/wasm-dag`), `pnpm typecheck`, `pnpm lint`, `pnpm test`
  (81 tests across 10 files), and `pnpm build` pass (Node 22).

### Infrastructure

- **GitHub:** `ahmxdiqbal/icma` (public).
- **Vercel:** project `icma` in team `ahmxdiqbals-projects`, root `web`, git deploys from `main`
  (`icma-lovat.vercel.app`).
- **Neon Postgres:** `icma-db` (free plan, `iad1`, Postgres 18, **344.4 MB / 512 MB** used). Holds
  `0005_bundles.sql` + `0006_bundles_english.sql` with all **20,282** gzipped bundles (`20,282`
  English & Arabic titles, `8,013` English & Arabic convergence points, `401,198` entries, `573,734`
  chains, `322,544` distinct `v6`-extracted matns; sub-ms lookup and diacritic-insensitive trigram
  search).
- **Modal:** `icma-runs` and `icma-hf-cache` volumes (~$14–16 remaining of $30 free credit; caches
  `QCRI/Fanar-2-27B-Instruct` and `v6` tagger weights).

## Results so far

- **Stage 1 matn tagger (`v6_r2`, 2026-12-15), on locked audited 300-entry exam (`data/tagger/v5_locked/test.jsonl`):**
  - `hadith-kg.db` built-in span: `37.7%–40.7%` exact matn.
  - Baseline v1 (`rulings2-claude`): `87.67%` (`263/300`) exact matn.
  - **`5× CAMeLBERT-CA v6` Teacher (`camelbert-ca-v6-biomatn`, 2.1 GB):** **`92.33%` (`277/300`)**
    exact matn, `98.81%` words, `99.17%` at 80% cov, `95.56%` at 90% cov.
  - **`1× CAMeLBERT-CA v6` Distilled Student (`camelbert-ca-v6-student`, 422 MB, distilled over 36k unlabeled hadiths):**
    **`91.33%` (`274/300`)** exact matn, **`98.87%`** words (highest), **`99.58%` (`239/240`)** at
    80% cov, **`97.04%`** at 90% cov.
  - `v7` narrator-coreference experiment tied Fold 0 (`90.33%`) and was rejected.
- **Stage 1 wired into `pipeline/` (2026-12-20):**
  - **`score-wording` on unseen Round 2 (172 chains / 81 entries):**
    - Rules only: `108/172 (62.8%)` chains, `50/81 (61.7%)` entries.
    - `5× Teacher` + rules: `118/172 (68.6%)` chains, `55/81 (67.9%)` entries.
    - **`1× Student` + rules:** **`122/172 (70.9%)` chains, `57/81 (70.4%)` entries** raw
      (~**81.4%** accounting for ~18 chains differing solely on post-Oct-18 settled `أن`/addressee
      rulings); `67/67` (100%) on ʿUbāda multi-chain gold.
  - **End-to-end ʿUbāda (`extract-matns` + `export --tagger-predictions`):**
    - Runs locally in **7.1s** (`89/98` `local_auto`), **0 warnings**, **$0** API cost.
    - **53/98** entry spans improved vs `hadith-kg.db` (*"خذوا"* `63 → 92`, revelation scene
      `8 → 37`); **124/141** chains with complete matns (`117 extracted` + `7 inherited`, `76`
      distinct wordings; remaining `17` are `8 partial`, `8 similar`, `1 reference`).

## Open decisions, waiting on Ahmed

1. Keep `ahmxdiqbal/icma` public on GitHub or make it private?
2. Back up winning `v6` weights (`camelbert-ca-v6-student` and `camelbert-ca-v6-biomatn`) to Hugging
   Face Hub?

## Next steps

1. Design & train Step 2 specialist ICMA models to attribute / reconstruct intermediate narrator
   wording above the leaf collections.
2. Use `v6`-extracted matns across the 20,282 bundles to refine `hadith-kg`'s `group_id` buckets
   where unrelated matns were lumped together or parallel matns split apart.

## Commands

```bash
cd pipeline && .venv/bin/pytest -q && .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy src tests
cd pipeline && .venv/bin/python -m icma.cli extract-matns --db ../data/raw/hadith-kg/hadith-kg.db --group 730 --anchors 4153,3495,1239 --corrections ../corrections/hadith-kg.json --id ubada-khudhu-anni --title "'Ubada b. al-Samit: khudhu 'anni" --work-dir ../data/work/ubada-stage1 --out ../data/work/ubada-stage1/stage1-matns.json
cd pipeline && .venv/bin/python -m icma.cli export --db ../data/raw/hadith-kg/hadith-kg.db --group 730 --anchors 4153,3495,1239 --corrections ../corrections/hadith-kg.json --tagger --id ubada-khudhu-anni --title "'Ubada b. al-Samit: khudhu 'anni" --out ../web/data/traditions/ubada-khudhu-anni.json
cd pipeline && .venv/bin/python -m icma.cli score-wording --db ../data/raw/hadith-kg/hadith-kg.db ../eval/gold/chain-wording/*.json
cd train && .venv/bin/pytest -q
cd web && pnpm typecheck && pnpm lint && pnpm test && pnpm build
```
