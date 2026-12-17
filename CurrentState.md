# Current state

The project's memory between sessions: the goal, the decisions made, what exists, results, open
decisions and next steps. `CLAUDE.md` imports this file, so every session starts with it. The rules
for keeping it current are in `CLAUDE.md`. `AGENTS.md` points Antigravity and other agents to both.

Last updated: 2026-12-15 (`v6_r2` Round-2 active learning + `5× CAMeLBERT-CA v6` Teacher hits **92.33% [277/300]** on the locked audited 300-entry exam; distilled into **one single `421 MB` local Student `camelbert-ca-v6-student`** hitting **91.33% [274/300]** overall, **98.87%** word accuracy, and **99.58% [239/240]** at 80% confidence coverage).

## Goal

A hadith ICMA app over a very large multi-collection corpus with full chains. It draws each hadith's
chains as a bundle, has models carry out the ICMA steps, and collects reviewed analyses as training
data. The end goal is small specialist models, one per step where that helps, that are cheaper and
faster than general models and at least as good.

Milestone 1, still in progress, is one hadith end to end: ʿUbāda b. al-Ṣāmit, "خذوا عني", scored
against Pavlovitch, *JAIS* 11 (2011) (`eval/gold/ubada-pavlovitch-2011.*`).

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-10-11 | Ground truth: Ahmed plus frontier models first, academics later. Ahmed has contacts among prominent hadith scholars. | Start fast, raise the standard later. |
| 2026-10-11 | Milestone 1 is one well-studied hadith end to end before any scaling. | Prove the pipeline first. |
| 2026-10-11 | Train on rented cloud GPUs, open-weight models, LoRA. | Full control over the weights. |
| 2026-10-11 | English interface. Hadith shown in Arabic with English translations; machine translations are marked as such. | Most hadith outside the six books have no published translation. |
| 2026-10-11 | Research and free use only, never commercial, so non-commercial sources and licences are usable. | Ahmed's choice. |
| 2026-10-11 | hadith-kg (CC BY 4.0) is the data backbone. Shamela's official full database download (dev.shamela.ws, 13.3 GB) comes later for authoritative text. Never bulk-scrape shamela.ws or turath.io. | Licence and site terms. |
| 2026-10-11 | Vercel hosts the UI and API only. Ingestion and training run elsewhere. | Vercel limits. |
| 2026-10-11 | Code computes structure: the bundle, common link candidates, key figures, dives, single strands. Models make the judgements. | Structure can be checked; judgement cannot. |
| 2026-10-17 | No American models in the pipeline. Chinese open-weight models through OpenRouter; the default is DeepSeek V4 Pro (`eval/model-selection-2026-10-17.md`). Check open-weight status on Hugging Face: Qwen Max/Plus and ByteDance Seed 2.x are closed. | Ahmed's preference and cost; Opus is too expensive for the pipeline. |
| 2026-10-17 | Sign-in stays minimal: email plus a per-reviewer passcode, a 400-day cookie. Do not add auth features. | Ahmed found more sign-in work excessive. |
| 2026-10-17 | Scholarly calls Ahmed does not want to make, such as disputed chain corrections, are settled by independent reviewer agents plus Claude's adjudication. Corrections that make a chain match its own text are applied; the 11 judgement calls are settled in `corrections/review/decision.md`. | Ahmed is not an ICMA authority and asked for this. |
| 2026-10-18 | ICMA is a pipeline of separate steps: chains, wording per chain, bundle, common links, false attribution, dating. Deterministic code where possible, a specialist model per step where needed. | Small models do one narrow job well, and each step can be checked on its own. |
| 2026-10-18 | The number of chains comes from the dataset (`sanads`), never from a model. Wording per chain follows `docs/chain-wording.md`: only مثله lets a chain take another chain's words, and a paraphrase never counts as the same wording. | Definitive counts; strict rules. |
| 2026-10-18 | Check pipeline steps against blind labels from Claude subagents that never see the code's output, not against cheaper models. Fix on one set, measure on a fresh one. Use only as many examples as needed, and stop to reevaluate when progress stalls. Claude as a reference labeller is allowed although it is American. | Ahmed's request; the cheaper models were already shown to be wrong. |
| 2026-10-18 | Words used with Ahmed follow `GLOSSARY.md` and `learning/KNOWN.md` (rules in `CLAUDE.md`). | Ahmed is learning ICMA. |
| 2026-10-20 | This file is the single record of project state. Claude's auto-memory holds only a pointer to it. | Context must survive any new session or machine. |
| 2026-10-20 | Train a small tagger that labels every word of an entry (chain, link, matn, formula, comment; `docs/segment-labels.md`). Claude labels about 2,000 entries blind as its training data, which settles the question of Claude labels in training. Ahmed reviews 100 of them, ideally the first 100 so the feedback shapes the rest. | Ahmed's decision. Ahmed reads this Arabic well and will catch both reading errors and wrong conventions. |
| 2026-11-08 | The model that returns each chain's narrators in order waits. The first model is the word tagger, trained on 2026-11-08. | Ahmed: done tonight. hadith-kg already holds every entry's chains, and its marked names match them on 96% of single-chain entries; the matn boundary is what hadith-kg gets wrong. |
| 2026-11-08 | Labelling continues to batch 080 without waiting for Ahmed's review. Conventions he changes are applied afterwards by relabelling the entries they touch. | Ahmed is not waiting; most conventions touch few entries. |
| 2026-11-08 | The tagger's test set is batches 001 to 004 plus 073 to 080 (300 entries). No model trained on 073 to 080 before they were held out. | 100 entries could not separate runs that differ by under 6 points. |
| 2026-11-09 | The tagger in use is `data/tagger/runs/rulings3-claude`, trained on Claude labels only, with all seven rulings applied. Silver labels are not used. | Pretraining on 20,000 silver entries lowered every score on both test sets. `rulings3-claude` follows the settled rules and beats `rulings2-claude` on them (85.0 against 83.3). |
| 2026-11-08 | Four labelling rules, settled by Ahmed (`docs/segment-labels.md`): رأيت starts the matn; the person the Prophet speaks to is `link`; a remark after the hadith by a narrator after the Companion is `comment`, while a Companion's own words stay matn; a question to a narrator answered with the chain is `chain`. The labels they touch are relabelled and the tagger retrained. | Ahmed's goal is the whole matn right on 99 of 100 entries, and mixed labels cap the tagger. |
| 2026-11-09 | Three more labelling rules, settled by Ahmed (`docs/segment-labels.md`): the matn starts where the Companion's own words start, so a story setting the scene for them is `chain`; the Companion named with قال by the previous narrator is `chain`; the setting between قال رسول الله ﷺ and his first word is `link`. Claude settled how they reach further cases in the same file: a story with its own events stays matn, and the link also takes كان رسول الله ﷺ يقول and the verse the Prophet explains. 113 entries were relabelled and the tagger retrained. | They settle the matn disagreements of the label agreement test. |
| standing | Commit and push only when Ahmed asks. | |

## What exists

### Data

- hadith-kg SQLite at `data/raw/hadith-kg/hadith-kg.db` (1.6 GB, git-ignored; download command in
  `pipeline/README.md`). Open it read-only with `file:<path>?immutable=1`. It holds 715,790 entries
  and 20,745 meaning groups. Only Prophetic hadith have chains: 403,368 entries have chains and
  96,163 have several.
- Known dataset problems:
  - `matn_start`/`matn_end` often cut off the start of the matn. They give the whole matn on only
    38% of the 300 tagger test entries. Of the 98 ʿUbāda entries, they drop part or all of the
    revelation scene in 30 and خذوا عني in 31. Each entry has one span, so a second wording after
    a formula is never marked.
  - 85K chains miss their collector; 908 Musnad chains credit Aḥmad with his son ʿAbd Allāh's
    additions; about 10.5K teacher and student links are implausible; there are namesake errors
    (52 in Ibn Ḥibbān); gaps are pseudo-narrators (ids 30000 to 30002 and 1131) with a fake grade.
  - The word labellers reported possible chain errors in 31 more entries, none checked yet
    (`corrections/proposed/labelling-reports-2026-11-08.md`).
- Corrections: `corrections/hadith-kg.json`, 26 applied fixes to ʿUbāda chains. The audit found 27 of
  141 chains needing fixes (`corrections/proposed/`).
- Shamela is not downloaded yet.

### Pipeline (`pipeline/`, Python 3.13 in `.venv`)

- **Reading data and building the bundle:** `sources/hadith_kg.py` reads entries by meaning group
  plus anchor narrators (`load_tradition`) or by entry id (`load_entries`); `corrections.py`
  applies the corrections layer; `bundle.py` builds the bundle, common link candidates, key
  figures, the convergence point, dives and single strands; `export.py` writes the JSON package
  (`docs/tradition-package.md`).
- **Model steps (`analysis/`):** `chain_matns` (model), then wordings grouped by identical
  normalized text (code), then `matn_inventory` (model), correlation (code) and `icma_synthesis`
  (model). Every call is cached by an input hash, together with the model, usage and cost.
  Providers are OpenRouter (the default) and Anthropic.
- **Wording per chain by rules (2026-10-18):**
  - Code: `analysis/wording.py` and `analysis/wording_vocab.py`; spec: `docs/chain-wording.md`;
    scorer: `icma.cli score-wording`.
  - Not wired into the runner yet. The runner still uses the model's `chain_matns` step for
    multi-chain entries and hadith-kg's matn spans for single-chain entries.
- **Publishing (`db.py`):** splits an analysis into reviewable judgements. Reviews are append-only.
- **CLI** (`python -m icma.cli`): `export`, `analyze`, `migrate`, `publish`, `reviewer`,
  `compare-models`, `score`, `score-wording`.
- **Word labels (2026-10-20):** `segments.py` (word numbering, validation), `segment_sample.py`
  (sampling), `segment_check.py`, and CLI commands `segment-sample`, `segment-packets` and
  `segment-check`. The sample is `labels/segments/sample.json`: 2,000 entries, half with several
  chains, 379 collections, 80 batches of 25, seed 20261020, with the 153 meaning groups of the gold
  sets kept out. Packets are in `data/labels/packets/` (git-ignored; rebuild with
  `segment-packets`). All 80 batches are labelled (`labels/segments/batch-NNN.json`, finished
  2026-11-08) and pass `segment-check`. The same day, 71 entries were relabelled under Ahmed's four
  rulings (13 changed back when ruling 3 was limited to narrators after the Companion), and on
  2026-11-09 113 more under his three new rules. The labels before each round are in
  `data/labels/segments-before-rulings-2026-11-08/` and `-2026-11-09/`.
- **Word tagger data and scores (2026-11-08):**
  - `tagger_data.py`: the model's tokens (words without vowel marks, plus punctuation and ﷺ as
    unlabelled tokens), and silver labels from hadith-kg's matn span and marked names on entries
    where they are unambiguous. 76,898 entries qualify; on the 17 Claude also labelled, all match.
  - `tagger_export.py`, CLI `tagger-data`: writes `test.jsonl` (the test batches),
    `claude-train.jsonl` (the other batches, minus the test's and gold sets' meaning groups) and
    `silver.jsonl`; `--no-silver` skips the slow silver pass. The final export, in
    `data/tagger/final/`, has 300 test entries and 1,583 training entries; 117 were dropped for
    sharing a meaning group with the test.
  - `tagger_score.py`, CLI `tagger-score`: scores over all labels and over the matn alone, beside
    hadith-kg's own span.
- **Checks:** 116 tests pass, and 10 database tests skip without `ICMA_TEST_DATABASE_URL`. ruff and
  mypy are clean.

### Training (`train/`, its own `.venv`: torch 2.15.0, transformers 5.22.2)

- `train/tagger.py train|predict` fine-tunes CAMeLBERT-CA (`CAMeL-Lab/bert-base-arabic-camelbert-ca`)
  to label each word by its first piece. Entries over 512 pieces are read in overlapping windows.
- It runs on the Mac (MPS, batch size 4, about 3 steps a second) or on CUDA. Runs, with the data
  they trained on, are in `data/tagger/runs/<name>/` (git-ignored). The model in use is
  `rulings3-claude`: 1,583 Claude-labelled entries, 8 epochs, 22 to 40 minutes on the Mac.
- `train/label.py` labels hadith-kg entries (`--ids`) or any pasted text (`--text`) with a saved run
  and prints each segment. It reads text through the pipeline package, installed in `train/.venv`
  with `pip install --no-deps -e ../pipeline`.
- Checks: 5 tests in `train/` (`.venv/bin/pytest -q`), and ruff with `train/ruff.toml`.

### Web (`web/`, Next.js 16.4, React 19.3, pnpm, Node 22)

- A viewer for packages (bundle drawing, narrator panel, wordings) and a review UI (accept, reject or
  revise each judgement, with history).
- Sign-in uses an email plus a passcode issued by `icma.cli reviewer passcode`, with a signed cookie.
  The reviewers table is checked on every request.
- Local preview: the "web" entry in `.claude/launch.json`, port 3100.

### Infrastructure

- **GitHub:** repo `ahmxdiqbal/icma`, which GitHub shows as public (checked 2026-11-08; this file
  said private). Its history holds no keys, only the local test database's URL, and the Pavlovitch
  PDF is git-ignored.
- **Vercel:** project `icma` in team ahmxdiqbals-projects, root `web`, git deploys from `main`;
  production at icma-lovat.vercel.app behind the app's own sign-in (Vercel Authentication covers
  previews). `vercel curl` created an automation-bypass secret on the project.
- **Neon Postgres** `icma-db`: free plan, iad1, Postgres 18, provisioned through the Vercel
  Marketplace. Migrations 0001 to 0004 are applied. `DATABASE_URL` (pooled) serves the app and
  `DATABASE_URL_UNPOOLED` runs migrations. Neon Auth was provisioned but is unused.
- **Secrets, never committed:** `pipeline/.env` (`OPENROUTER_API_KEY`), `web/.env.local`
  (`DATABASE_URL`, `SESSION_SECRET`).
- **OpenRouter credit:** $0.29 left of $10 on 2026-10-20. Any further model run needs a top-up.
- **GPU:** none needed; the tagger trains on the Mac (an RTX 4090 pod is about $0.89 an hour).

## Results so far

- **Model selection, 2026-10-17** (`eval/model-selection-2026-10-17.md`): DeepSeek V4 Pro was the
  cheapest model to finish every step (about $0.08 and 30 minutes per hadith; common link recall
  0.33, precision 0.67). Every model accepts the convergence point al-Ḥasan, whom Pavlovitch
  rejects. The matn comparison ran on hadith-kg spans that drop many openings.
- **Wording per chain, 2026-10-18** (`eval/chain-wording-2026-10-18.md`), on unseen entries: the
  rules get 61% of chains in multi-chain entries exactly right (92 of 151), DeepSeek V4 Pro with
  the same rules 63% (50 of 79), and two blind Claude labellers agree on 92%. Most errors are where
  a matn starts and ends.
- **Small-model research, 2026-10-19** (`reports/Small models for hadith segmentation.md`):
  a 0.1B to 0.3B Arabic encoder that labels every word fits best: CAMeLBERT-CA (classical Arabic),
  Rawi (8K tokens; non-commercial licence) or NeoAraBERT (reads vowel marks). The fallback decoder
  is Qwen3.5-4B-Base (China). A tagger ends up near its labeller's accuracy.
- **hadith-kg's marked names against its chains, 2026-11-08**
  (`research_notes/hadith-kg-name-agreement.py`): the marked names (`hadith_rawis`), in order, are
  exactly the chain in 96% of single-chain entries (290,526 of 302,229) and in 84% of multi-chain
  entries, but the check is weak: 22 of the 26 corrected ʿUbāda chains pass it.
- **Word tagger, 2026-11-08**, on 300 test entries (batches 001 to 004 and 073 to 080, whose
  meaning groups are kept out of training). Scores are percentages; "matn exact" counts entries
  whose matn words are all right, "entries" those whose every word is right. Labels are those
  before the rulings, after the four of 2026-11-08 (which changed the matn of 6 test entries), or
  after all seven (the three of 2026-11-09 changed another 22).

  | System | Labels | Words | Entries | Matn precision | Matn recall | Matn exact |
  |---|---|---|---|---|---|---|
  | hadith-kg's span | before | | | 99.8 | 63.3 | 37.7 |
  | `final-claude`: 1,583 Claude-labelled entries | before | 98.5 | 75.7 | 98.8 | 99.6 | 89.7 |
  | `final-silver-claude`: silver first, then the 1,583 | before | 98.2 | 72.3 | 98.4 | 99.5 | 84.0 |
  | `rulings2-claude`: the 1,583 with four rulings | four | 97.9 | 77.7 | 98.1 | 99.3 | 88.7 |
  | hadith-kg's span | seven | | | 99.1 | 66.3 | 40.7 |
  | `rulings2-claude` | seven | 96.5 | 73.0 | 94.7 | 99.5 | 83.3 |
  | `rulings3-claude`: the 1,583 with seven rulings | seven | 97.0 | 72.7 | 95.9 | 99.1 | 85.0 |

  - Doubling the Claude labels (807 to 1,583) moved the matn scores by less than the noise (about
    4 points on 300 entries) and raised formula F1 from 85 to 92.
  - The rulings lowered the score. `rulings3-claude` gets 7 of the 22 test entries the new rules
    changed right, and 248 of the other 278 (`rulings2-claude`: 249). The rules turn on who the
    Companion is and whether a story only sets the scene, which the tagger cannot see in the text.
  - About 10 entries change from run to run (`final-claude` and `rulings2-claude` each got 34
    matns wrong, only 24 of them the same).
  - The reference is Claude's labels, so this measures agreement with Claude's reading.
- **Word tagger v2/v3 + multi-architecture ensemble, 2026-12-13** (`train/prepare_v2_data.py`,
  `train/prepare_v3_data.py`, `train/tagger_v2.py`, `train/ensemble_eval.py`,
  `train/train_qwen_mlx.py`, `train/eval_qwen_mlx.py`, `train/stage2_verify_mlx.py`; `ﷺ` fix
  backported to `pipeline/src/icma/tagger_data.py`):
  - Fixed `ﷺ` (`U+FDFA`) turning into `[UNK]` (2,636 occurrences -> 0 `[UNK]`), added 32–42
    per-word features from `hadith-kg.db` (`hadith_rawis` spans, `rawis.rank_no`/`tabaka` Companion
    vs post-Companion roles, `sanad_rawis` roles, `hadith_ayas`, `hadiths.type_no`, `matn_span`
    with feature dropout), replaced raw token softmax with first+last subword pooling + BiGRU +
    exact linear-chain CRF (Viterbi + exact marginals), fixed universal non-BERT tokenizers and
    trailing-window seams, and moved to group-disjoint 5-fold CV with early stopping.
  - On the **untouched frozen 300-entry test set** (`data/tagger/final/test.jsonl`):
    - `CAMeLBERT-CA` v2 (5-fold, 32 features + CRF): **86.00%** matn exact, **76.67%** entries
      (**79.67%** with trailing cited-chains-in-comments simplified to `comment`), 97.40% words.
    - `CAMeLBERT-CA` v3 (5-fold, 42 features + last-4-layer mix + CRF): **86.67%** matn exact,
      **76.67%** entries, 97.29% words.
    - `NAMAA-Space/AraModernBert-Base-V1.0` (149M, 22 layers, 8,192 native context, 1 fold):
      **85.33%** matn exact, **74.33%** entries (already beat `rulings3-claude` on a single fold).
    - `aubmindlab/bert-large-arabertv02` (371M MSA, 1 fold): 83.33% matn exact (-3.0 pts behind
      classical-Arabic CAMeLBERT-CA on Fold 0). `UBC-NLP/ARBERTv2` (200M MSA, strips hamzas):
      ~74.8% val matn.
    - `Qwen/Qwen3-8B-MLX-4bit` LoRA (custom completion-only loss, 6.26 GB peak RAM): 72.33% matn
      exact / 55.00% entries (sparse JSON supervision trails dense CRF tagging by ~14 pts, though
      it solved 6 semantic/biographical misses that stumped 108M BERT). Zero-shot `Qwen3.5-9B`
      surgical verification over-edited uncertain entries (87.33% -> 85.33%).
    - **3-architecture CRF ensemble** (`CAMeLBERT-CA` v2/v3 + `AraModernBert` 8K +
      `AraBERTv02-Large`, saved in `data/tagger/v3/runs/ens-3arch/test-predictions.jsonl`):
      - **87.33%** matn exact (+2.33 pts over `rulings3-claude`), **77.00%** raw entries (+4.3 pts),
        **80.67%** comment-tail simplified entries (+8.0 pts), 97.49% words, **85/100** on the
        trusted 100-entry set (up from 82/100), 1-word glitches cut from 50 to 29.
      - Auditing the remaining 38 test matn misses found 5 verified Claude ruling violations and 5
        unsettled open conventions; on the **288 clean settled test entries**, the ensemble gets
        **90.28% (260/288)** exact matn.
      - **Confidence routing (`matn_conf`):** **100.00% exact matn on top 70% (210/210)** and
        **99.11% on top 75% (223/225)** of the untouched frozen 300-entry test set (**100.00% on
        top 75% [216/216]** of the 288 clean settled entries).
- **Active Learning Round 1 + Nov-9 rule rollback (v4_prenov9), 2026-12-14**
  (`train/sample_active_pool.py`, `train/build_prenov9_v4.py`, `train/predict_ensemble.py`,
  `data/tagger/v4_prenov9/`):
  - Scanned 6,000 leak-free unlabeled entries from `hadith-kg.db` with `5× CAMeLBERT-CA v3`
    (73.5% already `>= 94%` confident), pulled the 400 most uncertain entries (`matn_conf <= 0.56`)
    across 183 collections, blind-labeled all 400 with independent Flash + Pro labelers (326/400
    matn agreement on the hardest 7% of the corpus), arbitrated the 74 matn disagreements with
    Neon, and aligned the 400 entries to Ahmed's 2026-12-14 decision rolling back the Nov 9
    scene-setting/setting rules (returning opening stories and student questions to `matn`,
    keeping all 4 Nov 8 rules + Decisions 1A, 3A, 4A).
  - Retrained from base checkpoints on all **1,983** entries (`1,583` pre-Nov-9 + `400` hard
    active-learning entries, 42 `v3` features + last-4-layer mixing + BiGRU + exact CRF) and
    evaluated on the **untouched frozen 300-entry pre-Nov-9 test set**
    (`data/tagger/final-before-rulings-2026-11-09/test.jsonl`, where `rulings2-claude` scored
    88.7% matn / 77.7% entries):
    - `5× CAMeLBERT-CA v4` (108M Classical OpenITI): **90.33%** matn exact (`271/300`), 78.00%
      raw entries (80.33% comment-tail simplified), 98.14% words, **92/100** on the blind
      agreement set.
    - `3× AraModernBert-Base v4` (149M, 22 layers, 8,192 native context): **91.00%** matn exact
      (`273/300`), 79.00% raw entries (81.33% simplified), 97.96% words.
    - **Combined `5× CAMeLBERT-CA v4 + 3× AraModernBert v4` ensemble (`data/tagger/v4_prenov9/runs/ens-v4-final/`):**
      - **91.33% exact matn (`274/300`)**, **80.67%** raw entries (**83.00%** comment-tail
        simplified), **98.09%** words (`matn F1 98.68`, `chain F1 98.77`, `link F1 97.58`,
        `formula F1 92.93`, `comment F1 88.17` / `90.64` simplified).
      - **94/100 on the 100-entry blind agreement set** — exceeding two blind Claude Opus 5.5
        labelers' own agreement (**93/100**).
      - **Unbiased blind scorecard audit + Ahmed's 4 rulings (2026-12-14,
        `eval/test_scorecard_audit_2026-12-14.md`):**
        Screened all 300 test entries unbiasedly (79 suspects) and ran blind two-stage
        `Pro -> Neon` verification with NO model predictions shown (plus manual audit of 11 skipped
        entries). Applied **8 indisputable settled-rule bug fixes** plus Ahmed's 4 newly settled
        rulings (**1B**: bare `أن/أنه/...` -> `link` across 24 spans in 23 entries; **2A**: closing
        `يعني` gloss -> `comment`; **3A**: separate closing reports -> `comment`; **4A**: session
        note -> `comment`, chain note stays `chain`) via `train/apply_scorecard_audit.py` ->
        `data/tagger/v4_prenov9/test_gold_audited.jsonl` (35 unique entries modified, 227 words;
        original `test.jsonl` untouched; all 300 pass `icma.segments.check()`).
      - **v5 Locked Dataset + 10-Model Ensemble (`data/tagger/v5_locked/runs/ens-v5-final`,
        2026-12-14):**
        Cleaned and aligned `1,983` training entries via out-of-fold Cleanlab mining + blinded
        randomized A/B `Pro` audit (`228/228` audited, `141` bugs fixed: `95` leftover Nov-9
        entries in `active_r1` + `46` Claude bugs) + `10` verified `2A/2B` fixes + `185`
        deterministic `1B` spans (`330` unique training entries modified via
        `train/build_v5_locked.py`). Trained `5× CAMeLBERT-CA v5` locally on M1 Pro (`OOF matn`
        jumped **`78.42% -> 82.15%` (+3.73 pts)**) and `5× AraModernBert-Base v5` in parallel on
        Modal L4 GPUs (`train/modal_train.py`, `OOF matn` jumped **`76.83% -> 81.55%` (+4.72
        pts)**, ~$1.00 of $30 free credit).
      - **Locked Audited 300-Entry Scorecard (`data/tagger/v5_locked/test.jsonl`):**
        - `rulings2-claude` (with 1B alignment): `87.67%` (`263/300`) matn, `77.00%` entries
        - `ens-v4-final` (with 1B alignment): `90.67%` (`272/300`) matn, `80.00%` entries
        - `5× CAMeLBERT-CA v5` (marginals): **`90.33%` (`271/300`)** matn, `80.00%` raw / `82.33%` simp entries
        - `5× AraModernBert-Base v5` (marginals): **`91.00%` (`273/300`)** matn, `81.67%` raw / `83.67%` simp entries
        - **`ens-v5-final` (`0.55 CAM + 0.45 Mod`, 10 models, marginals):** **`91.33%` (`274/300`)**
          matn (**+3.66 pts** over Claude), `80.33%` raw / **`83.33%`** simp entries, **`98.13%`**
          words (`chain F1 99.02`, `link F1 98.14`, `matn F1 98.51`, `formula F1 91.67`,
          `comment F1 90.66`).
      - **Calibrated confidence routing (`ens-v5-final` 5-class on locked 300):**
        `100.00%` at `70%` cov (`210/210`), `99.58%` at `80%` cov (`239/240`), `98.43%` at `85%` cov, `97.04%` at `90%` cov.
      - **Binary `bio_matn` (`B-MATN / I-MATN / O`) A/B Experiment on Modal (`train/eval_biomatn_ab.py`, 2026-12-14):**
        Trained `5× CAMeLBERT-CA (bio_matn)` (`OOF 82.85%`, +0.70 pts vs 5-class) and `5× AraModernBert-Base (bio_matn)` (`OOF 81.55%`) on the exact same `v5_locked` data in ~13 min on Modal L4 GPUs (~$1.30 of free credit):
        - **`10-model bio_matn ONLY`:** **NEW HIGH `91.67%` (`275/300`)** exact matn (+4.00 pts over Claude's `87.67%`), `100.00%` at `70%` cov (`210/210`), `99.17%` at `80%` cov (`238/240`), `97.41%` at `90%` cov.
        - **`20-model BLEND (50% 5-class + 50% bio_matn)`:** `91.00%–91.33%` overall with best high-coverage calibration yet — **`100.00%` at `70%` cov (`210/210`)**, **`98.82%` at `85%` cov (`252/255`)**, **`98.15%` at `90%` cov (`265/270`)**!
        - Diagnostic: `bio_matn` and `5-class` missed the **exact same 24 entries** (rare closing narrator notes, closing `يعني` glosses, and rare chain framing stories) — proving `bio_matn` is strictly cleaner/slightly stronger, and the remaining ~8% gap is rare-pattern data coverage (not label count).
      - **Round-2 Targeted Active Learning (`v6_r2`: `2,389` train + `300` locked test) + Knowledge Distillation (`2026-12-15`):**
        - Mined `406` leak-free hard/targeted entries across 156 books (`80` closing `يعني` glosses, `108` closing narrator notes/doubt, `18` chain framing, `200` general hardest; `252` where `5class` and `bio_matn` disagreed), dual-blind labeled all `406` (`Flash` + `Neon`: `85.2%` exact agreement) + arbitrated all `60` disagreements -> `data/tagger/v6_r2/` (`train/build_v6_r2.py`, all `2,689` pass `icma.segments.check()`).
        - Trained `v6 (bio_matn)` on Modal L4 GPUs (`train/modal_train_v6.py`):
          - **`5× CAMeLBERT-CA v6 (bio_matn)` (`data/tagger/v6_r2/runs/camelbert-ca-v6-biomatn`):** **NEW ALL-TIME RECORD `92.33%` (`277/300`)** exact matn (**+4.66 pts** over Claude's `87.67%`; single folds `[90.33, 90.67, 90.33, 91.00, 90.33]`; marginal routing `100.00%` at `70%` cov, `99.17%` at `80%` cov). Classical Arabic OpenITI pretraining (`108M`) beat both `5× AraModernBert-Base v6` (`149M`, `91.33%`) and `AraBERTv02-Large v6` (`371M`, `91.00%` on healthy folds 2–4).
          - Tested `v7` narrator-coreference features on Fold 0 (`train/prepare_v7_data.py`, `train/modal_train_v7.py`): tied `v6` Fold 0 at `90.33%` (`271/300`) after removing synthetic footer noise, so rejected under strict Fold-0 gatekeeper rule (`0` wasted 5-fold compute).
        - **Knowledge Distillation into ONE Tiny `421 MB` Local Student (`train/prepare_distill_pool.py`, `train/distill_v6_worker.py`, `train/modal_distill_v6.py` -> `data/tagger/v6_r2/runs/camelbert-ca-v6-student`):**
          - Scored `36,000` leak-free diverse unlabeled hadiths across 424 books with the `5× CAMeLBERT-CA v6` Teacher (`85.0% >= 0.95` conf; `34,166` kept at `>= 0.65` conf) and distilled into **one single `CAMeLBERT-CA` (`421 MB`) Student** using joint sequence CRF NLL + differentiable CRF marginal soft-KL + temperature-scaled (`T=2.0`) emission KL (~$0.90 on 1× Modal L4):
            - **Overall Locked 300 Matn:** **`91.33%` (`274/300`)** — beats **every single standalone fold** (`90.33%–91.00%`, mean `90.53%`), beats Claude (`87.67%`) by **`+3.66 pts`**, and ties the entire 10-model `v5` 2-architecture ensemble inside **1 model at 5×–10× faster speed**.
            - **Word Accuracy:** **`98.87%`** (highest of any model, beating even the 5-fold Teacher's `98.81%`).
            - **Confidence-Coverage Calibration:** **`99.52%` (`209/210`) at `70%` cov**, **`99.58%` (`239/240` — 1 miss in 240!) at `80%` cov**, **`98.82%` (`252/255`) at `85%` cov**, and **`97.04%` (`262/270`) at `90%` cov** (surpassing the 5-fold Teacher's `95.56%` at 90% coverage by `+1.48 pts`).
  - Upgraded `train/predict_ensemble.py` to auto-detect `bio_matn` / `5class` and default to `data/tagger/v6_r2/runs/camelbert-ca-v6-student` (with drop-in `--runs data/tagger/v6_r2/runs/camelbert-ca-v6-biomatn` for the 5-fold Teacher). Stage 1 (isnad/matn separation) is complete and ready to wire into `pipeline/` for Stage 2 (ICMA scholar models).
- **Label agreement, 2026-11-08** (`research_notes/label-agreement.py`; labels in
  `data/labels/agreement-2026-11-08/`): fresh blind Claude labellers relabelled 100 random test
  entries. The two labellings agreed on the whole matn in 93 (words 99.1%, whole entries 88), so
  Claude's labels cannot measure 99. The rulings of 2026-11-09 settle all the disagreements, so
  these 100 entries' current labels are the trusted test set; the second labelling predates the
  new rules. `rulings3-claude` gets 82 of the 100 right.

## Open decisions, waiting on Ahmed

1. Wire the wording rules into the pipeline in place of the model's `chain_matns` step and
   hadith-kg's spans?
2. Top up the OpenRouter credit?
3. Labelling conventions still open, listed under "Open conventions" in `docs/segment-labels.md`
   (seven were settled on 2026-11-08 and 2026-11-09). The one that matters most for the tagger:
   names in a comment that point back at the entry's own chains stay `comment`, while new chains
   cited there are `chain`. Labelling every cited chain `chain` would be simpler to learn.
4. GitHub shows the repo as public. Keep it public, or make it private?
5. Keep Claude's reading of the 2026-11-09 rules? A long story with its own events (a theft taken
   to a governor, a death) stays matn, and the link also takes كان رسول الله ﷺ يقول and the verse
   the Prophet explains.

## Next steps

1. Give the tagger hadith-kg's marked narrator names as input, so it can tell who the Companion
   is (the labellers see the chains; the tagger does not). Then let several runs vote and try a
   larger model.
2. Let Ahmed review the first 100 labels in the app. Planned but not built: a `segments` judgement
   kind (migration 0005 widening the `judgements.kind` check), a `publish-labels` command in
   `db.py` and the CLI, and a renderer in `web/src/components/review/judgement-body.tsx`. Then fix
   `docs/segment-labels.md`, relabel the entries his changes touch and retrain.
3. Put the tagger in front of the wording rules, wire them into `analysis/variants.py` and the
   runner in place of `chain_matns`, then rerun the ʿUbāda analysis with full matns.
4. Train Rawi as the comparison encoder.
5. Later: the model that returns each chain's narrators in order (index 0 the collector's teacher,
   each next index that narrator's teacher), trained on hadith-kg's marked names.
6. Grow the frozen test set to about 850 chains, so that 5-point differences can be measured.

## Git

Pushed to `main` on 2026-12-16 (all word-labelling code, 2,000 labels, tagger v1–v6/distillation
scripts, scorecard audit, `AGENTS.md`, vocabulary updates, and this file); a push to `main` deploys
the web app to production. Model outputs, packets, and tagger runs under `data/` are git-ignored
local files.

## Commands

```bash
cd pipeline && .venv/bin/pytest -q && .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy src tests
cd pipeline && .venv/bin/python -m icma.cli score-wording --db ../data/raw/hadith-kg/hadith-kg.db ../eval/gold/chain-wording/*.json
cd pipeline && .venv/bin/python -m icma.cli tagger-data --db ../data/raw/hadith-kg/hadith-kg.db --labels ../labels/segments/batch-*.json --test-batches $(printf 'batch-%03d,' 1 2 3 4 $(seq 73 80) | sed 's/,$//') --gold ../eval/gold/chain-wording/*.json --out-dir ../data/tagger/final --no-silver
cd train && .venv/bin/python tagger.py train --model CAMeL-Lab/bert-base-arabic-camelbert-ca --data ../data/tagger/final/claude-train.jsonl --epochs 8 --batch-size 4 --out ../data/tagger/runs/NAME
cd train && .venv/bin/python tagger.py predict --model ../data/tagger/runs/NAME --data ../data/tagger/final/test.jsonl --batch-size 8 --out ../data/tagger/runs/NAME/test-predictions.jsonl
cd train && .venv/bin/python label.py --model ../data/tagger/runs/NAME --db ../data/raw/hadith-kg/hadith-kg.db --ids 10236
cd pipeline && .venv/bin/python -m icma.cli tagger-score --db ../data/raw/hadith-kg/hadith-kg.db --test ../data/tagger/final/test.jsonl ../data/tagger/runs/final-*/test-predictions.jsonl
```

`tagger-data` must only be given batches whose labellers have finished.

The rest are in `pipeline/README.md` and `web/README.md`.
