# Word labels for hadith entries

Every word of a hadith entry gets one of five labels. A small model learns to label words this way;
the rules in `docs/chain-wording.md` then give each chain its wording. Where a matn starts and ends
follows that document.

| Label | Covers | Examples |
|---|---|---|
| `chain` | The chains: transmission words, narrators' names and descriptions, ح, and joining words. | حدثنا يحيى بن يحيى، أخبرنا هشيم، عن منصور، كلاهما عن قتادة، قالا، ح |
| `link` | The words tying the last narrator to the Prophet, just before the matn. | قال: قال رسول الله ﷺ:، أن النبي ﷺ قال:، عن النبي ﷺ أنه، سمعت رسول الله ﷺ يقول |
| `matn` | The hadith's words: what the Prophet said or did, and the story around it. Also the words the collector quotes for one chain after a formula. | خذوا عني ...، كان رسول الله ﷺ إذا أنزل عليه ... |
| `formula` | The collector's words about how one chain's wording relates to another's. | بهذا الإسناد، به، مثله، نحوه، بمعناه، غير أن في حديثهما، وزاد فلان، وفي رواية فلان، واللفظ لفلان، ثم ذكر مثله، وذكر الحديث، a closing الحديث |
| `comment` | Everything else the collector, a narrator, or a later scholar or editor, adds: grading, sources, notes on narrators, explanations, a narrator's own remark after the hadith. | قال أبو داود: ...، هذا حديث حسن صحيح، رواه مسلم، قلت: ...، قال شيخنا، قال الحسن: فلا أدري أمن الحديث هو أم لا |

## Rules for unclear words

Settled by Ahmed on 2026-11-08 and updated on 2026-12-14 (rolling back the 2026-11-09 scene-setting/setting rules so opening stories and student questions after the chain return to `matn`, which also preserves question wording variants for ICMA):

Where the matn starts:

- The chain ends at the last narrator's name, transmission verb, and any blessings/epithets right
  after the last narrator (`رضي الله عنه`, `زوج النبي ﷺ`). Any opening story, scene-setting, visit,
  letter, or student question after the chain starts `matn` (2026-12-14 rollback of 2026-11-09).
- A bare `أن`, `أنه`, `أنها`, `أنهن`, `أنهم`, or `أنهما` directly after the chain (with no `قال`)
  is `link`, and `matn` starts on the next word (2026-12-14 Ruling 1B: `"عن نافع أن ابن عمر كان..."`
  puts `أن` in `link` and starts `matn` at `ابن`).
- `رأيت رسول الله ﷺ` starts the `matn`: in `"عن جابر قال: رأيت رسول الله ﷺ يرمي الجمرة"` the matn
  starts at `رأيت` (2026-11-08).
- When the report opens with the Prophet speaking (`قال رسول الله ﷺ`, `سمعت رسول الله ﷺ يقول`,
  `أن النبي ﷺ قال`), the `link` runs up to the Prophet's first word and includes the direct person
  spoken to (2026-11-08: `"قال رسول الله ﷺ لأبي ذر: يا أبا ذر ..."` starts `matn` at `يا`). Short
  time/place settings right after (`"ذات يوم ونحن عنده"`) return to `matn` (2026-12-14).
- A question to a narrator that he answers *directly with an isnad chain* stays `chain`, question
  and answer both: `"سألت الزهري عن رجل نسي القراءة، فقال: حدثني فلان، عن عبادة ..."` (2026-11-08).
  So does a framing story whose point is specifically who transmitted the chain (e.g., Yaḥyā b.
  Aktham's night with al-Maʾmūn giving his chain).

Where the matn ends:

- A narrator's own remark after the hadith is `comment`: `"قال الحسن: فلا أدري أمن الحديث هو أم لا"`
  (2026-11-08). It covers narrators after the Companion speaking in their own voice once the
  Prophet's words or the story have ended (doubt, a note on wording or on who said what, their own
  explanation, opinion or practice, word glosses, or a verse they cite), including bare anonymous
  closing `يعني ...` word glosses at the very end of the matn (2026-12-14 Ruling 2A: `"يعني الديك"`,
  `"يعني الحبل"`), separate non-variant reports/opinions quoted inside a closing note (Ruling 3A),
  and narration-session notes added after a formula (Ruling 4A: `"وابن المسيب جالس لا ينكر ذلك"`).
  A Companion's own words stay `matn`, such as Anas's `"فلم أزل أحب الدباء"`. Words of the main
  hadith reported inside a collector's closing note keep their split (`comment` + `chain` +
  `formula` + `matn`, 2026-12-14 Decision 3A), and copyist omission phrases like `"وذكر خصلة أخرى"`
  are `formula` (Decision 4A). Chain-wording/narrator-name variants and teacher confirmations
  (`"وقال: عبد الله بن عنمة"`, `"فأقر به وقال نعم"`) stay `chain` (Ruling 4A). A mid-matn remark
  or mid-matn `يعني` gloss where the hadith resumes afterward stays `matn`.

The rules on the person spoken to and the setting, on stories before the Companion's words, and
on a narrator's remark differ from `docs/chain-wording.md`, whose rules and code still keep these
in the matn. They are brought in line when the tagger replaces those rules in the pipeline.

Earlier rules:

- Blessings and epithets right after the last narrator (رضي الله عنه، زوج النبي ﷺ) are `chain`, and
  so is a note on him that ends where the link begins ("وكان عقبيا بدريا").
- A chain the collector cites inside his comment keeps `chain` on its names and transmission words;
  the words around it stay `comment`. In "قال أبو داود: روى وكيع أول هذا الحديث عن الفضل ..." the
  words قال أبو داود روى and أول هذا الحديث are `comment`, and وكيع ... عن الفضل ... is `chain`.
- A narrator who speaks again inside the matn to add a chain ("قال سفيان: ثم لقيت فلانا فحدثنيه عن
  ...") starts a `chain` at قال.
- واللفظ لفلان and لفظ فلان are `formula`. `docs/chain-wording.md` lists them with the collector's
  comment because, like a comment, they end the matn; that does not change their label here.
- Editors' insertions such as "سورة النساء آية 15" or "/18" take the label of the words around them.
- When no rule fits, choose the closest one and add a note to the entry.

## Example

Ṣaḥīḥ Muslim, hadith-kg entry 10236:

| Words | Label |
|---|---|
| وحدثنا يحيى بن يحيى التميمي، أخبرنا هشيم، عن منصور، عن الحسن، عن حطان بن عبد الله الرقاشي، عن عبادة بن الصامت | `chain` |
| قال: قال رسول الله ﷺ: | `link` |
| خذوا عني خذوا عني، قد جعل الله لهن سبيلا ... والثيب بالثيب جلد مائة والرجم | `matn` |
| وحدثنا عمرو الناقد، حدثنا هشيم، أخبرنا منصور | `chain` |
| بهذا الإسناد مثله | `formula` |

## Stored form

One file per batch in `labels/segments/`. Each entry lists its segments as `[first word, label]` in
order; a segment runs up to the next segment's first word. Words are numbered over the normalized
text (`icma.arabic.normalize`), so each label maps back to exact characters in the source.
`python -m icma.cli segment-check <file>` validates a batch and prints every segment.

## Open conventions, waiting on Ahmed's review

The labellers of batches 001 to 080 followed these choices, or split on them. Entries they touch
have notes in the batch files. Once Ahmed rules, the rules above change and the entries are
relabelled.

Where the matn starts:

- A narrator's lone قال (or يقول, يذكر, يقسم) before his story is `link`.
- سمعت رسول الله ﷺ or أن النبي ﷺ followed by a verb other than قال or يقول (يقرأ، يمد) is `link`, and
  the matn starts at the verb.
- A narrator's hedge on whether the hadith reaches the Prophet ("لا أعلمه إلا رفعه") is `link`.

Inside and after chains:

- عن النبي ﷺ before مثله or نحوه, before ح, or at the end of a chain cited in a comment is `link`,
  although no matn follows it.
- وبه or وبإسناده opening an entry is `chain` in most batches and `formula` in 022 and 026.
- A remark on how short a chain is (أعلى من هذا بدرجة، عاليا) is `chain` in most entries and
  `comment` in 347173.

Formula or comment:

- لم يذكر about a missing narrator is `comment`; about missing words, `formula`.
- Notes on how a chain, not the matn, is worded (زاد الحربي ابن مالك، وفي حديث الصفار: حدثني، وقال
  عبد الله بن عنمة) are labelled `comment`, `chain` or `formula` in different batches.
- A narrator's words that split the matn between chains ("قال أحدهما") are `formula`, although the
  table above says a formula is the collector's.
- Words after نحوه with only a colon before them are `matn`.
- به closing a chain cited in a comment is `formula`; the rule for the words around a cited chain
  would make it `comment`.

Comments:

- In "رواه مسلم عن قتيبة", مسلم and the cited chain are `chain`; a bare "رواه مسلم" stays `comment`.
- Names in a comment that point back at the entry's own chains stay `comment`; only chains the
  entry does not otherwise give are `chain`. This is the tagger's largest source of errors.
  Labelling every cited chain `chain` would be simpler to learn.
- The names after al-Tirmidhī's وفي الباب, and reports quoted inside a comment, are labelled both
  ways.
- A critic's remark by a narrator in the chain ("قال الطبراني: لا يروى ...") is `comment`.
- A gloss on a word ("والرمة: العظام") is `comment` when it reads as the collector's and `matn` when
  a narrator's; يعني glosses inside a matn stay `matn`.
