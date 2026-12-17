# Possible hadith-kg chain errors reported while labelling words

The Claude subagents that labelled the words of batches 005 to 080 (`labels/segments/`), and those
that relabelled entries under Ahmed's rulings of 2026-11-09, compared each entry's text with the
dataset's chains and reported the mismatches below. None has been checked.
Each needs the same audit as the ʿUbāda chains (`ubada-audit-report.md`) before a fix goes into
`corrections/hadith-kg.json`. Where the batch file has a note on the entry, the note gives the
detail.

| Hadith | Batch | Reported problem |
|---|---|---|
| 118436 | 002 | The chain names ʿAbd Allāh b. ʿUmar where the text has Ibn ʿAbbās writing to Abū Mūsā. |
| 505914 | 012 | جدي, the grandfather of al-Bāqir, is read as ʿAlī b. Abī Ṭālib; it is al-Ḥusayn b. ʿAlī. |
| 365124 | 023 | The words after the formula reach Anas through al-Ḥasan al-Baṣrī, a chain the dataset does not list. |
| 342951 | 030 | The text's first chain skips from Abū ʿAlī Muḥammad b. Aḥmad to Hishām b. ʿUrwa; the dataset's chain has Sufyān and the narrators between them. |
| 7845 | 033 | Yazīd b. Sharīk is missing from the chain. |
| 304892 | 036 | One man is split into two narrators: the collector's note identifies Abū al-Naḍr as ʿĀṣim b. Hilāl, and the dataset lists both. |
| 697873 | 038 | The Companion in the chain does not match the text. |
| 340948 | 040 | The narrator is read as ʿAbd Allāh b. al-Mughaffal where the text has ʿAbd Allāh b. Maʿqil, and Maʿqil b. Muqarrin is listed after Ibn Masʿūd as the earliest narrator, though Maʿqil is the one asking. |
| 714134 | 044 | The chain has Hushaym where the text has Abū Muʿāwiya. |
| 357848 | 044 | The chain's last narrator is wrong. |
| 540455 | 056 | The text gives three chains and the dataset two; it joins the Sulaymān b. al-Mughīra chain to Sulaymān b. Ḥarb's. |
| 179655 | 057 | Chain 220446 does not match the text, which gives Musaddad, Yaḥyā, Zayd al-ʿAmmī, Abū al-Ṣiddīq al-Nājī, Abū Saʿīd. |
| 535594, 151336 | 058 | People in the story are listed as narrators. |
| 18239, 299752, 387607, 495785, 655197 | 058 | Names in the chain differ from the text. |
| 200727 | 060 | Thābit and Abū ʿImrān stand in a row in one chain, though both are Ḥammād's teachers, which makes two chains. |
| 120206 | 062 | Abū al-Khayr is missing from a chain. |
| 416428 | 063 | A narrator in the chain is wrong. |
| 492151 | 065 | The text implies an unnamed man between Abū Qilāba and Anas, whom the chain leaves out. |
| 704819 | 070 | Ṭāwūs is listed between ʿIkrima and Ibn ʿUmar; he is the man ʿIkrima told the story to. |
| 654692 | 072 | The text gives three chains and the dataset one. |
| 661133 | 072 | ʿAbd Allāh is read as Ibn Masʿūd; in this chain from Muslim's Ṣaḥīḥ he is Ibn ʿUmar, a namesake error. |
| 690468 | 072 | Ibn Masʿūd is listed after Ubayy b. Kaʿb, but he appears only in Zirr's question. |
| 362055 | 079 | Ibn Masʿūd's own saying, which opens the entry (سمعت عبد الله بن مسعود يقول), has no chain in the dataset. |
| 306863 | 080 | يحيى بن ميمون is read as Yaḥyā b. Zakariyyāʾ al-Hamdānī and أبو أيوب as Ṣaʿṣaʿa b. Muʿāwiya; both look like namesake errors. |
| 320220 | 080 | The text names Aḥmad b. Muḥammad b. Yaḥyā and Mihrān as the collector's two teachers; chain 331003 makes Aḥmad Mihrān's student, and both chains leave out the collector. |
| 368896 | 080 | The dataset gives this entry the chains of entry 368894; the chain written in this entry is not among them. |

One report is about the text, not a chain: in 535288 (batch 068) خيرة looks like a misprint for
حيوة, the name in the dataset's chain.
