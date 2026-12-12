# Commercial dataset candidate audit: MASSIVE, Common Voice and Bengali QA

Audit date: 2026-12-13  
Project: Shikhi  
Qualification branch: `docs/shikhi-result-50-ddp-production-qualification-2026-12-12`  
Scope: source/licence research and candidate selection only. No dataset training or Shikhi implementation changes.

## Executive decision

| Candidate | Intended stream | Current decision |
|---|---|---|
| AmazonScience/MASSIVE 1.1 | Bengali-English task-oriented NLU / structured instruction-response conversion | **Advance to Kaggle structural audit** |
| Mozilla Common Voice Bengali 27.0 | Bengali monolingual transcript corpus | **Promising; defer due download size and different task** |
| BigScience ROOTS Bengali QA subset | Bengali extractive QA | **Hold: upstream licence-chain inconsistency and access gate** |
| csebuetnlp/squad_bn | Bengali extractive QA | **Exclude from commercial pool: CC BY-NC-SA 4.0** |

No candidate in this report is approved for training yet. MASSIVE is the strongest next candidate for a controlled Kaggle structural and quality audit.

## 1. AmazonScience/MASSIVE 1.1

References:
- Hugging Face dataset: https://huggingface.co/datasets/AmazonScience/massive
- Official repository: https://github.com/alexa/massive
- Data notice: https://github.com/alexa/massive/blob/main/NOTICE.md
- Source SLURP repository: https://github.com/pswietojanski/slurp
- MASSIVE paper: https://arxiv.org/abs/2204.08582

### Task and size

MASSIVE 1.1 is a parallel multilingual natural-language-understanding dataset with Bengali (Bangladesh, `bn-BD`) and English (United States, `en-US`) locales. It covers 18 domains, 60 intents and 55 slot types. The dataset card reports 19,521 utterances per language and lists these public split sizes for each locale:

| Locale | Train | Validation/dev | Test | Public split total |
|---|---:|---:|---:|---:|
| Bengali (`bn-BD`) | 11,514 | 2,033 | 2,974 | 16,521 |
| English (`en-US`) | 11,514 | 2,033 | 2,974 | 16,521 |

The difference between the card's 19,521 per-language headline and the 16,521 rows in the listed public splits is 3,000 per language. Treat those additional examples as unavailable/held out unless the dataset files establish otherwise; do not assume they are part of the public train/dev/test files.

The dataset was created by professional translators localizing English SLURP utterances into other languages. This gives it a clear bilingual/task-oriented use case, but its scope is virtual-assistant single-shot NLU, not broad open-domain conversation.

### Licence chain

The official MASSIVE `NOTICE.md` states:
- The MASSIVE dataset text is licensed CC BY 4.0.
- MASSIVE was created by localizing/translating English SLURP text.
- SLURP text is licensed CC BY 4.0.

The SLURP `LICENSE.txt` explicitly distinguishes:
- Textual part: CC BY 4.0.
- Audio part: CC BY-NC 4.0.

The MASSIVE repository's `LICENSE.txt` separately applies Apache 2.0 to the repository/code. Do not confuse the code licence with the dataset licence. For this text-only candidate, use only the text covered by the CC BY 4.0 data notice and SLURP textual licence. Do not use SLURP audio under the CC BY-NC terms.

CC BY 4.0 allows commercial reuse and adaptation subject to attribution and other licence conditions. Preserve the dataset/source citations and identify transformations. This is a dataset-level rights review, not a legal opinion or a guarantee about every individual record.

### Suitability for Shikhi

Potentially useful as a separate task-oriented instruction-tuning stream:
- Input: Bengali or English user utterance.
- Target: structured intent and slot representation, preferably deterministic JSON.
- Preserve original `intent`, slot annotations, locale, split and record IDs.
- Use Bengali and English as separate language records; maintain bilingual pair IDs if the source provides reliable alignment.
- Keep it separate from generic open-domain instruction-response and monolingual language-model corpora.

Do not directly merge its native fields into the current SFT pipeline until the record schema and target conversion have been inspected. No Shikhi training code change is justified at this stage.

### Required Kaggle audit

Before training:
1. Load only `bn-BD` and `en-US`.
2. Inspect actual schema, row counts, sample records, and locale/partition fields.
3. Verify official train/dev/test split labels.
4. Check exact and normalized duplicates within and across splits for each locale.
5. Check Bengali/English pair alignment and whether IDs correspond across locales.
6. Check empty fields, malformed slot annotations, label coverage and class/domain imbalance.
7. Confirm that no English/Bengali parallel pair or duplicated utterance crosses train/dev/test.
8. Preserve raw files, source revision, transformation code, attribution and SHA-256 fingerprints.
9. Only then create a Shikhi-compatible candidate conversion and review examples manually.

## 2. Mozilla Common Voice Bengali 27.0

References:
- Dataset portal: https://commonvoice.mozilla.org/en/datasets
- Dataset rights: https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/
- Dataset documentation: https://common-voice.github.io/common-voice-docs/en/datasets/

Mozilla documentation states that Common Voice language datasets are released under CC0-1.0, and the current Data Collective listing shows Bengali scripted speech 27.0 under CC0-1.0, with a listed package size of approximately 24.85 GB. The current documentation says releases are accessed through Mozilla Data Collective and users must not attempt to identify speakers.

Potential role:
- A separate Bengali monolingual transcript corpus for language adaptation/continued-pretraining research.
- Text transcripts only; no need to process audio or demographic fields for Shikhi's current text-only model.
- Spoken-language sentences may differ substantially from formal written Bangla and should be measured as a domain-specific source.

Decision: promising rights posture for language transcripts, but defer bulk download. First determine whether a text-only transcript export or filtered download is practical. Do not mix it into the instruction/response SFT dataset.

## 3. BigScience ROOTS Bengali QA subset

Reference:
- https://huggingface.co/datasets/bigscience-data/roots_indic-bn_bengali_question_answering
- Original Bengali QA source: https://doi.org/10.5281/zenodo.4557874
- SQuAD 2.0 source: https://rajpurkar.github.io/SQuAD-explorer/

The ROOTS subset's card declares CC BY 4.0 and requires agreement to the BigScience Ethical Charter before access. Its own description says the Bengali QA data is a translation of SQuAD 2.0.

The original Bengali QA Zenodo record also declares CC BY 4.0, but SQuAD 2.0 is distributed under CC BY-SA 4.0. This creates an unresolved licence-chain/relicensing question for the translated derivative. A downstream card's CC BY tag alone does not resolve upstream ShareAlike obligations.

Decision: hold. Do not download or train until the rights chain is clarified. The dataset is also extractive QA rather than general SFT.

## 4. csebuetnlp/squad_bn

Reference:
- https://huggingface.co/datasets/csebuetnlp/squad_bn

The dataset card declares CC BY-NC-SA 4.0 and describes a Bengali QA corpus curated from SQuAD 2.0, TyDi-QA and machine translation. This is not commercially compatible.

Decision: exclude from the commercial training pool.

## Next execution step

Completed: metadata/schema, split, duplicate/leakage, paired-locale, slot syntax, slot-method and annotation-confidence audits of MASSIVE 1.1 for `bn-BD` and `en-US` in Kaggle. Next: materialize and validate baseline, strict and broader derived NLU subsets. Do not train or alter Shikhi's training implementation. Keep all three data streams separate:
1. monolingual text for language adaptation;
2. parallel bilingual text for cross-lingual tasks;
3. instruction/response or task-labelled data for SFT.

Production readiness remains **NOT CERTIFIED**.


## 5. MASSIVE 1.1 Kaggle structural audit results

Audit date: 2026-12-13  
Audited locales: `bn-BD` and `en-US`  
Source archive SHA-256: `4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577`

### Raw locale and split integrity

Each locale contains 16,521 records:
- Train: 11,514
- Dev: 2,033
- Test: 2,974

Bengali and English share all 16,521 record IDs. For every paired ID, intent, partition and scenario match. No locale-only IDs were found.

### Annotation syntax and slot counts

The Kaggle parser audit found no malformed bracketed slot annotations in either locale.

| Metric | Bengali | English |
|---|---:|---:|
| Records containing slots | 11,121 | 11,126 |
| Annotated slot occurrences | 16,111 | 16,171 |
| Malformed annotation records | 0 | 0 |

Slot labels are embedded in `annot_utt`; there is no top-level `slots` field in these JSONL records.

### Bengali `slot_method` consistency

The audit compared the multiset of slot labels parsed from Bengali `annot_utt` with the slot labels listed in `slot_method`. Results:

| Classification | Records |
|---|---:|
| Exact slot-label count match | 16,076 |
| Multiplicity-only difference | 432 |
| True slot-label-set difference | 13 |
| Total | 16,521 |

Partition breakdown:

| Partition | Exact match | Multiplicity-only | Label-set difference |
|---|---:|---:|---:|
| Train | 11,207 | 295 | 12 |
| Dev | 1,967 | 66 | 0 |
| Test | 2,902 | 71 | 1 |

The 432 multiplicity-only cases contain the same set of slot labels in both structures, but one or more labels occur a different number of times. This indicates that `slot_method` must not be interpreted as a one-entry-per-slot-occurrence alignment structure. It may describe slot-type-level translation/localization decisions.

The 13 label-set differences all have one or more method-only labels; no Bengali annotation-only labels were found. A paired English inspection of all 13 IDs found that every method-only label is present in that record's English `annot_utt` but absent from its Bengali `annot_utt`. This is evidence of cross-locale annotation asymmetry, not proof that the Bengali annotations should be automatically amended. Examples include:
- ID `1134`: English has `time`; Bengali has only `timeofday`.
- ID `2350` (test): English has `house_place`; Bengali has only `color_type`.
- ID `5641`: English has `music_genre`; Bengali has no annotated slot.

Do not copy English slot annotations into Bengali automatically. The Bengali wording and span must be independently validated before any annotation correction. Preserve all source records, including the test record, unchanged.

### Method value variants

The Bengali method values counted:
- `translation`: 10,093
- `localization`: 4,636
- `unchanged`: 948
- `unchanged_translation`: 7
- `unchanged_localization`: 6

The last two values are not among the three method categories documented in the official schema description. Preserve them verbatim and flag them as undocumented variants. Do not silently map them to `translation`, `localization` or `unchanged`.

### Qualification and processing policy

1. Treat `annot_utt` as the source of slot occurrence labels and spans.
2. Treat `slot_method` as auxiliary method metadata, not as a per-occurrence slot alignment.
3. Do not filter records solely because of multiplicity-only differences.
4. Flag the 13 cross-locale label-set asymmetries for review; do not automatically repair or exclude them.
5. Preserve undocumented method values verbatim and report them in the audit manifest.
6. Keep the original test partition immutable.
7. Keep paired locale IDs aligned in any derived datasets.
8. Slot-type multiset agreement across locales is a structural diagnostic only; it does not establish exact span alignment or semantic correctness.

These results qualify the files for continued structural processing with documented exceptions. They do not establish semantic annotation accuracy or production readiness. MASSIVE remains a separate task-oriented intent/slot NLU stream, not generic open-domain SFT.



## 6. MASSIVE confidence-qualified subset specification

The following criteria were previously agreed and are the controlling definitions for derived subsets. Grammar and spelling judgments remain metadata; they are not eligibility filters.

### Shared slot eligibility

For each paired Bengali/English record ID:
- If the Bengali record contains one or more annotated slots, require Bengali `slots_score == [1, 1, 1]`.
- If the Bengali record contains no annotated slots, require Bengali `slots_score == [2, 2, 2]`.
- Require the Bengali and English `annot_utt` slot-label multisets to match exactly.
- Do not use `slot_method` count equality as an eligibility condition. It is auxiliary metadata and has documented multiplicity and cross-locale asymmetries described above.

### Intent eligibility

- **Strict:** Bengali `intent_score == [1, 1, 1]`.
- **Broader:** all three Bengali intent judgments must be in `{1, 2}`; no judgment may be `0`.

### Expected joint counts

These are previously calculated expected counts and must be rechecked against the materialized output:

| Split | Strict | Broader |
|---|---:|---:|
| Train | 6,953 | 7,498 |
| Dev | 1,273 | 1,366 |
| Test | 1,884 | 2,006 |
| **Total** | **10,110** | **10,870** |

The full cleaned baseline remains the coverage-preserving dataset. Strict and broader are separate derived subsets and must not replace it. Preserve original IDs, locale, partition, intent, scenario, utterance, annotations, judgments, slot methods and source metadata in each derived record. Keep Bengali and English paired by ID and apply the same eligibility decision to both locales.

The complete cleaned test split remains the primary benchmark. Strict and broader test subsets are diagnostic filtered views only; never replace or relabel the complete test benchmark.

### Required generation checks

After materialization:
1. Recompute eligibility from raw judgments and parsed slot labels rather than trusting cached counts.
2. Confirm the observed counts match the expected counts above, or stop and investigate.
3. Confirm every selected ID exists in both locales and has exactly one record per locale.
4. Confirm selected Bengali/English IDs match exactly within each split.
5. Confirm no record was moved between source partitions.
6. Confirm the full baseline and original test files remain byte-for-byte unchanged.
7. Generate per-file SHA-256 hashes and a manifest recording criteria, counts, source archive hash, source file hashes and exclusions.
8. Do not start training as part of this generation step.
