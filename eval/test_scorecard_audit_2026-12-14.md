# 300-Entry Pre-Nov-9 Test Scorecard Audit (2026-12-14)

## 1. Purpose & Integrity Guarantees

- **Original untouched files preserved:** Neither `data/tagger/final-before-rulings-2026-11-09/test.jsonl` nor `data/tagger/v4_prenov9/test.jsonl` was modified.
- **Audited gold file:** `data/tagger/v4_prenov9/test_gold_audited.jsonl`, generated reproducibly by `train/apply_scorecard_audit.py` with exact word-boundary assertions and `icma.segments.check()` validation on all 300 entries.
- **Unbiased audit methodology (zero model-prediction leakage):**
  1. Built a 79-entry suspect pool across all 300 test entries from the union of: misses from any model (`rulings2-claude`, `CAMeLBERT-CA v4`, `AraModernBert v4`, `ens-v4-final`), `agreement-2026-11-08` disagreements, and blind structural triggers (closing `يعني`, narrator doubt `لا أدري`/`أشك`, mid-chain/closing named speakers, addressees).
  2. Ran a **blind two-stage review** (`Pro` Stage 1 -> `Neon` Stage 2) with **no local model predictions shown** — reviewers only saw the Arabic text, `hadith-kg` chain/Companion metadata, current gold labels, and settled rules (`docs/segment-labels.md`).
  3. Audited all **11 entries skipped by Stage-1 Pro** manually word-by-word (`15464`, `155079`, `389953`, `492231`, `652400`, `653696`, `655396`, `658735`, `658969`, `659852`, `673273`), recovering 2 indisputable bugs (`658969`, `673273`) and 1 open-convention case (`652400`).
  4. Cross-checked closing anonymous `يعني` glosses against the pre-Nov-9 training set (`11 matn` vs `5 comment`) and `docs/segment-labels.md` (line 126, Open Conventions) and deliberately moved all 3 bare closing `يعني` entries (`302516`, `385692`, `652400`) to **UNSETTLED** instead of guessing.
- **Zero silent changes on ambiguous cases:** Only **8 indisputable settled-rule violations** (142 words total) were fixed. All **10 UNSETTLED** open-convention entries were left **untouched** pending Ahmed's rulings.

---

## 2. The 8 Verified Fixes Applied to `test_gold_audited.jsonl`

Every fix below is a 100% clear-cut violation of a rule settled by Ahmed on 2026-11-08 (`docs/segment-labels.md`). Notice that 3 of the 8 (`218625`, `340825`, `442163`) were caught purely by the unbiased scan — our ensemble had previously received **false credit** on them!

| # | `hadith_id` | Book | Words Changed | Change | Exact Settled Rule | Effect on `ens-v4-final` (conf) |
|---|---|---|---|---|---|---|
| 1 | `142382` | معرفة السنن والآثار للبيهقي | `[89..99]` | `matn -> comment` | Nov 8 Rule 3B (downstream narrator closing fiqh remark) | `False -> False` (`0.596`) |
| 2 | `218625` | مصنف عبد الرزاق | `[36]`, `[37..44]` | `formula/matn -> comment` | Nov 8 Rule 3B (post-hadith historical note decades after Companion's death) | `True -> False` (`0.688`) |
| 3 | `306575` | معجم ابن المقرئ | `[46]` | `matn -> link` | Nov 8 Rule 2B (direct addressee after `قال رسول الله ﷺ`) | `False -> True` (`0.841`) |
| 4 | `340825` | موضح أوهام الجمع والتفريق | `[96..111]` | `matn -> comment` | Nov 8 Rule 3B (downstream narrator closing note, explicitly called `كلام عمر بن سويد`) | `True -> False` (`0.604`) |
| 5 | `380761` | المدونة الكبرى لمالك | `[31..48]` | `matn -> comment` | Nov 8 Rule 3B (post-hadith fiqh opinion mentioning Saʿīd b. al-Musayyib) | `False -> False` (`0.518`) |
| 6 | `442163` | جامع البيان للطبري | `[101..170]` | `matn -> comment` | Nov 8 Rule 3B (downstream narrator Ibn Jurayj speaking after Mujāhid's report ends) | `True -> False` (`0.422`) |
| 7 | `658969` | أسد الغابة | `[65..71]` | `matn -> comment` | Nov 8 Rule 3B (downstream narrator Muḥammad b. Abī Laylā's closing genealogical note) | `False -> True` (`0.984`) |
| 8 | `673273` | فضائل القرآن لأبي عبيد | `[64..73]` | `matn -> comment` | Nov 8 Rule 3B (Shuʿba's closing transmission-doubt remark before 3rd chain) | `False -> True` (`0.693`) |

### Detailed Before/After Record

1. **`142382`** (*Maʿrifat al-Sunan*):
   - **Phrase `[89..99]`:** `قَالَ قَتَادَةُ : هَذَا مَا لَمْ يَطْعَمَا الطعام ، فَإِذَا طَعِمَا غُسِلا جَمِيعًا`
   - **Translation:** *"Qatāda said: 'This is so long as neither has eaten food; once they eat, both are washed.'"*
   - **Why fixed (`matn -> comment`):** Qatāda is a Tabi'i narrator speaking in his own voice after ʿAlī's hadith ends (followed immediately by al-Bayhaqī's grading `[100..112]`). Textbook Nov 8 Rule 3B.

2. **`218625`** (*Muṣannaf ʿAbd al-Razzāq*):
   - **Phrase `[36..44]`:** `قَالَ : وَكَتَبَ فِيهِ عُمَرُ بْنُ عَبْدِ الْعَزِيزِ إِلَى الأَمْصَارِ`
   - **Translation:** *"He said: 'And ʿUmar b. ʿAbd al-ʿAzīz wrote regarding this to the garrison cities.'"*
   - **Why fixed (`[36] formula -> comment`, `[37..44] matn -> comment`):** Ibn ʿUmar died in 73/74 AH; ʿUmar b. ʿAbd al-ʿAzīz reigned 99–101 AH. This is a later narrator's post-hadith historical note after `مثله` (`[35]`). Textbook Nov 8 Rule 3B.

3. **`306575`** (*Muʿjam Ibn al-Muqriʾ*):
   - **Phrase `[46]`:** `لِلأَنْصَارِ` (in `قَالَ رَسُولُ اللَّهِ ﷺ لِلأَنْصَارِ : إِنَّكُمْ سَتَرَوْنَ بَعْدِي أَثَرَةً...`)
   - **Translation:** *"The Messenger of Allah ﷺ said **to the Anṣār**: 'You will see selfishness after me...'"*
   - **Why fixed (`matn -> link`):** Nov 8 Rule 2B explicitly places the direct addressee right after `قال رسول الله ﷺ` inside `link` (e.g., `"قال رسول الله ﷺ لأبي ذر: يا أبا ذر..."` starts `matn` at `يا`).

4. **`340825`** (*Mūḍiḥ Awhām al-Jamʿ wa-l-Tafrīq*):
   - **Phrase `[96..111]`:** `قَالَ عُمَرُ : إِنَّمَا ذَكَرْتُ ذَلِكَ إِنَّهُ قِيلَ عِنْدَهَا : لا يَشُمُّ الْمُحْرِمُ الطِّيبَ ، يَعْنِي عَائِشَةَ بِنْتَ طَلْحَةَ`
   - **Translation:** *"ʿUmar [b. Suwayd] said: 'I only mentioned that because it was said in her presence: a pilgrim in iḥrām does not smell perfume' — meaning ʿĀʾisha bint Ṭalḥa."*
   - **Why fixed (`matn -> comment`):** ʿUmar b. Suwayd is a downstream narrator speaking after ʿĀʾisha's hadith ends; al-Khaṭīb's very next line explicitly calls it `كلام عمر بن سويد` ("the words of ʿUmar b. Suwayd"). Textbook Nov 8 Rule 3B.

5. **`380761`** (*al-Mudawwana*):
   - **Phrase `[31..48]`:** `وَقَالَ : وَكَانَ عُثْمَانُ بْنُ عَفَّانَ ، وَسَعِيدُ بْنُ الْمُسَيِّبِ ، يَقُولَانِ : إِذَا أَجْمَعَ الْمُسَافِرُ عَلَى مُقَامِ أَرْبَعَةِ أَيَّامٍ أَتَمَّ الصَّلَاةَ`
   - **Translation:** *"And he said: 'ʿUthmān b. ʿAffān and Saʿīd b. al-Musayyib used to say: if a traveler resolves to stay four days, he prays full prayers.'"*
   - **Why fixed (`matn -> comment`):** Ibn ʿUmar's Prophetic report ends at `للطائف` (`[30]`). Saʿīd b. al-Musayyib outlived Ibn ʿUmar by ~21 years; this is Ibn Wahb's/a later narrator's closing fiqh remark. Textbook Nov 8 Rule 3B.

6. **`442163`** (*Tafsīr al-Ṭabarī*):
   - **Phrase `[101..170]`:** `قَالَ ابْنُ جُرَيْجٍ : لَمَّا عَمَدَ النَّبِيُّ ﷺ لِمَوْعِدِ أَبِي سُفْيَانَ ... وَاتَّخَذَتْ مَاءَ قُدَيْدٍ مَوْعِدِي`
   - **Translation:** *"Ibn Jurayj said: 'When the Prophet ﷺ set out for Abū Sufyān's appointment...' [historical gloss + verse of poetry]."*
   - **Why fixed (`matn -> comment`):** Chain 2 (`عن ابن جريج عن مجاهد بنحوه وزاد فيه: وهي بدر الصغرى`) ends at `[100]`. Ibn Jurayj (downstream narrator) then adds his own historical commentary and poetry in his own voice. Textbook Nov 8 Rule 3B.

7. **`658969`** (*Usd al-Ghāba*):
   - **Phrase `[65..71]`:** `قال محمد : هي أخت ابن شداد لأمه`
   - **Translation:** *"Muḥammad [b. ʿAbd al-Raḥmān b. Abī Laylā] said: 'She [Bint Ḥamza] is Ibn Shaddād's maternal half-sister.'"*
   - **Why fixed (`matn -> comment`):** Muḥammad b. Abī Laylā (6th-gen narrator in the chain) adds a closing genealogical explanation after Bint Ḥamza's hadith ends at `النصف` (`[64]`). Textbook Nov 8 Rule 3B.

8. **`673273`** (*Faḍāʾil al-Qurʾān*):
   - **Phrase `[64..73]`:** `قَالَ : وَأَكْثَرُ عِلْمِي أَنِّي قَدْ سَمِعْتُهُ مِنْهُ ، وَلَكِنِّي أَشُكُّ فِيهِ`
   - **Translation:** *"He [Shuʿba] said: 'To the best of my knowledge I heard it from him [directly], though I have doubt about it.'"*
   - **Why fixed (`matn -> comment`):** Shuʿba's closing transmission-doubt remark right after the 2nd matn (`فلا تختلفوا فيه`, `[61..63]`) ends and right before the 3rd chain (`حدثنا أبو النضر...`, `[74]`) begins. Textbook Nov 8 Rule 3B (note: the mid-matn gloss/doubt in the 3rd matn `[101..105]` and `[112..127]` stay `matn` per rule).

---

## 3. Side-by-Side Model Scores: Raw vs. Audited Scorecard

| Model | Raw 300 Matn | Audited 300 Matn | Raw 300 Entry | Audited 300 Entry | 100-Entry Blind Agreement (Raw -> Aud) |
|---|---:|---:|---:|---:|---:|
| `rulings2-claude` (Claude pre-Nov-9 baseline) | 88.67% (266) | 88.33% (265) | 77.67% | 77.33% | 89/100 -> 89/100 |
| `5× CAMeLBERT-CA v4` (marginals) | 89.67% (269) | 90.67% (272) | 78.33% | 78.00% | — |
| `3× AraModernBert-Base v4` (marginals) | 89.67% (269) | 90.33% (271) | 79.33% | 79.33% | — |
| **`ens-v4-final` (`0.55 CAM + 0.45 Mod`, marginals)** | **91.33% (274)** | **91.33% (274)** | **80.67%** | **80.33%** | **94/100 -> 94/100** |
| `ens-v4-final` (emissions) | 90.67% (272) | 91.00% (273) | 80.00% | 80.00% | 93/100 -> 93/100 |

### Confidence Routing Calibration (`ens-v4-final`, marginals)

Because the 1 high-confidence miss (`658969`, conf `0.984`) was a scorecard bug while all 3 false-credit drops (`218625`, `340825`, `442163`) already had low confidence (`0.42–0.69`), the audited scorecard makes high-confidence routing **cleaner and tighter**:

| Threshold (`matn_conf`) | Coverage | Raw 300 Matn Acc | Audited 300 Matn Acc |
|---|---:|---:|---:|
| `>= 0.99` | 60.7% (182/300) | 100.00% (182/182) | **100.00% (182/182)** |
| `>= 0.94` | 73.3% (220/300) | 99.09% (218/220) | **99.55% (219/220)** |
| `>= 0.85` | 81.3% (244/300) | 98.77% (241/244) | **99.18% (242/244)** |
| `>= 0.80` | 83.7% (251/300) | 97.61% (245/251) | **98.41% (247/251)** |
| `>= 0.70` | 88.0% (264/300) | 97.35% (257/264) | **98.11% (259/264)** |
| `all (0.00)` | 100.0% (300/300) | 91.33% (274/300) | **91.33% (274/300)** |

---

## 4. Ahmed's 4 Convention Rulings Applied (`1B, 2A, 3A, 4A`) — Scorecard Now 100% Locked

On 2026-12-14 Ahmed settled all 4 open conventions, and `train/apply_scorecard_audit.py` applied them across all 300 entries (`docs/segment-labels.md` updated to match):

1. **Ruling 1B (`bare أن/أنه/أنها/أنهن/أنهم/أنهما` directly after `chain` with no `قال` -> `link`):**
   - Applied across **24 spans in 23 test entries** (`57414`, `107457`, `118503`, `199709`, `290267`, `311264`, `311857`, `314325`, `318988`, `340825`, `381709`, `424708`, `426668`, `490047`, `492069`, `494189`, `533143`, `559447`, `567066`, `598178` ×2, `669430`, `690626`, `703506`), bringing them into 100% consistency with `17913` and `715156`.
2. **Ruling 2A (bare anonymous closing `يعني X` gloss at end of matn -> `comment`):**
   - Applied to **3 entries:** `302516` (`[34..37] يعني الركعتين بعد العصر`), `385692` (`[57..58] يعني الحبل`), `652400` (`[46..47] يعني الديك`).
3. **Ruling 3A (separate reports/opinions quoted inside a closing note -> `comment`):**
   - Applied to **2 entries:** `123548` (`[101..111] أنه قال كان يقال مس اللحية في الصلاة واحدة أو دع`), `155895` (`[60..95] ولكن أخبرني من شهد عمر يستسقي بالناس... حتى مطرنا`).
4. **Ruling 4A (narration-session note after formula -> `comment`; chain-name/confirmation stays `chain`):**
   - Applied to **1 entry:** `492069` (`[96..101] وابن المسيب جالس لا ينكر ذلك` -> `comment`); `690626` kept as `chain`.

**Total locked changes:** `35` unique entries modified (`227` words total), all `300/300` passing `icma.segments.check()`.

### Final Locked Scorecard Baseline (Models Trained *Before* `1B/2A/3A/4A`)

| Model | As-is (pre-1B trained) | With deterministic 1B alignment | 100-Entry Blind Agreement (w/ 1B) |
|---|---:|---:|---:|
| `rulings2-claude` | 80.00% (240/300) | **87.67% (263/300)** | 88/100 |
| **`ens-v4-final` (marginals)** | **84.33% (253/300)** | **90.67% (272/300)** | **91/100** |

*Note:* The small dip on `ens-v4-final` (`91.33% -> 90.67%` with 1B; `conf>=0.94`: `98.64%`, `217/220`) is because `v4` was trained *before* `1B` (194 training spans) and `2A` (11 training closing `يعني` glosses) were applied to `train.jsonl`. Aligning `train.jsonl` to `1B/2A/3A/4A` + fixing training-set bugs and retraining is the clean next step.
