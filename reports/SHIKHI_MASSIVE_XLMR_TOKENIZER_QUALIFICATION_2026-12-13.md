# Shikhi MASSIVE XLM-RoBERTa Tokenizer Qualification

**Audit date:** 2026-12-13  
**Repository:** `shamiursunny/shikhi-lang`  
**Status:** Tokenizer/offset compatibility, structural BIO projection, and corrected character-first BIO round-trip consistency checks passed for the tested baseline dataset. NLU model performance and production readiness remain unevaluated.

## 1. Purpose and scope

This report records a tokenizer-only compatibility assessment for the Shikhi MASSIVE intent-and-slot dataset. It compares:

- `FacebookAI/xlm-roberta-base`
- `google-bert/bert-base-multilingual-cased`

The assessment used Hugging Face Transformers **5.20.2** and fast-tokenizer mode (`use_fast=True`). Both tokenizer assets loaded successfully.

No model weights were downloaded, no model training or inference was performed, no dataset files were modified, and no Shikhi application/source code was changed.

## 2. Dataset evaluated

Dataset input directory in Kaggle:

```text
/kaggle/input/datasets/shamiur/shikhi-massive-qualified-dataset/datasets/massive/baseline/
```

| Locale | Split | Records |
|---|---:|---:|
| bn-BD | train | 11,166 |
| bn-BD | dev | 2,002 |
| bn-BD | test | 2,974 |
| en-US | train | 11,166 |
| en-US | dev | 2,002 |
| en-US | test | 2,974 |
| **Total** | | **32,284** |

The audit used the six baseline JSONL files. It did not train on the test split or change any split.

## 3. Tokenizer configuration observed

| Property | XLM-RoBERTa | mBERT |
|---|---:|---:|
| Model ID | `FacebookAI/xlm-roberta-base` | `google-bert/bert-base-multilingual-cased` |
| Fast tokenizer | Yes | Yes |
| Vocabulary size | 250,002 | 119,547 |
| Reported maximum input length | 512 | 512 |
| Unknown token | `<unk>` | `[UNK]` |

## 4. Full-dataset results

### XLM-RoBERTa

| Locale / split | Records | Mean content tokens | P95 | Maximum | Unknown tokens | Slots aligned / slots |
|---|---:|---:|---:|---:|---:|---:|
| bn-BD train | 11,166 | 10.52 | 20 | 95 | 0 | 11,061 / 11,061 |
| bn-BD dev | 2,002 | 10.24 | 20 | 41 | 0 | 1,990 / 1,990 |
| bn-BD test | 2,974 | 10.32 | 20 | 96 | 0 | 2,811 / 2,811 |
| en-US train | 11,166 | 8.22 | 16 | 43 | 0 | 11,117 / 11,117 |
| en-US dev | 2,002 | 8.10 | 15 | 32 | 0 | 1,989 / 1,989 |
| en-US test | 2,974 | 8.03 | 15 | 70 | 0 | 2,815 / 2,815 |

**XLM-R aggregate slot boundary alignment:** 31,783 / 31,783 (100%).

### Multilingual BERT

| Locale / split | Records | Mean content tokens | P95 | Maximum | Unknown tokens | Unknown-token rate | Slots aligned / slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| bn-BD train | 11,166 | 16.13 | 31 | 120 | 1,718 | 0.954005% | 11,061 / 11,061 |
| bn-BD dev | 2,002 | 15.78 | 30 | 62 | 280 | 0.886188% | 1,990 / 1,990 |
| bn-BD test | 2,974 | 15.80 | 30 | 152 | 404 | 0.860032% | 2,811 / 2,811 |
| en-US train | 11,166 | 8.63 | 17 | 50 | 0 | 0% | 11,117 / 11,117 |
| en-US dev | 2,002 | 8.49 | 16 | 32 | 0 | 0% | 1,989 / 1,989 |
| en-US test | 2,974 | 8.46 | 16 | 64 | 0 | 0% | 2,815 / 2,815 |

**mBERT aggregate Bengali unknown tokens:** 2,402.  
**mBERT aggregate slot boundary alignment:** 31,783 / 31,783 (100%).

## 5. Structural checks

The full-dataset audit reported the following for both tokenizers across all six files:

| Check | XLM-RoBERTa | mBERT |
|---|---:|---:|
| Annotation reconstruction errors | 0 | 0 |
| Invalid tokenizer offsets | 0 | 0 |
| Non-monotonic offset starts | 0 | 0 |
| Annotated slot boundaries exactly aligned | 31,783 / 31,783 | 31,783 / 31,783 |
| Utterances over 512 content tokens | 0 | 0 |

The annotated text was parsed to recover slot character spans. Reconstructed plain text was compared with the corresponding `utt`. The tokenizer was called with `return_offsets_mapping=True`; special tokens were excluded from content-token statistics and boundary comparisons.

The boundary test required each slot's character start to match a token start and its character end to match a token end. The offsets were also checked for valid bounds and monotonic start positions.

## 6. Interpretation

XLM-RoBERTa is the stronger tokenizer candidate for this Bengali/English NLU dataset:

- It produced zero unknown tokens in the evaluated data.
- Bengali mean token counts were materially lower than mBERT in all three splits.
- It achieved exact start-and-end boundary alignment for all 15,862 annotated slots across the three Bengali splits and all 15,921 annotated slots across the three English splits.
- Its longest observed utterance contained 96 content tokens, well below the reported 512-token limit.

mBERT also passed the tested slot-boundary checks, but produced 2,402 Bengali unknown-token occurrences and substantially more Bengali subword tokens.

## 7. Decision

**Advance `FacebookAI/xlm-roberta-base` as the preferred tokenizer and encoder candidate for Shikhi's experimental MASSIVE NLU component.**

This is a tokenizer and character-offset compatibility decision only. It does **not** certify model quality, production readiness, or suitability as a replacement for Shikhi's existing generative language-model pipeline.

## 8. Limitations

The audit does not establish:

- intent classification accuracy, macro-F1, or per-intent performance;
- slot-filling precision, recall, or F1;
- cross-lingual transfer quality or fairness between Bengali and English;
- robustness to text outside this dataset;
- model memory, throughput, GPU/TPU training behavior, or deployment readiness;
- external human-reviewed correctness of the source annotations.

The corrected character-first audit below establishes implementation-level projection and round-trip consistency under the tested tokenizer-offset assumptions. It is not an external gold-standard review.

## 9. Reproducibility notes

- Kaggle notebook: `Shikhi_MASSIVE_Integration_Audit`
- Transformers: `5.20.2`
- Tokenizers loaded with `use_fast=True`
- Initial smoke sample: deterministic 1,000 records per locale, seed 42.
- Full audit: all records from all six baseline JSONL files.
- No HF authentication token was configured; public tokenizer downloads nevertheless completed successfully.
- Dataset contents were read-only inputs during this audit.

## 10. XLM-R offset behavior and structural BIO projection audit

A subsequent investigation examined XLM-R fast-tokenizer offsets in Bengali utterances containing Unicode format controls and standalone SentencePiece metaspace tokens.

### Offset findings

- The tokenizer's normalizer maps Bengali U+200C ZERO WIDTH NON-JOINER, U+200D ZERO WIDTH JOINER, and U+200B ZERO WIDTH SPACE to spaces in its normalized representation.
- These characters remain present in the original dataset strings. Observed examples place ZWNJ or ZWJ inside annotated slot values.
- A standalone token displayed as `▁` can have an offset over meaningful original text, including a Bengali virama. It must not be discarded indiscriminately.
- In the tested examples, standalone `▁` tokens were treated as redundant only when their complete offset span was also covered by another non-marker token.
- Original utterance strings and annotations were not normalized or modified.

### Full-dataset structural BIO projection results

The follow-up Kaggle audit processed all six baseline JSONL files using `FacebookAI/xlm-roberta-base` in fast-tokenizer mode.

| Locale / split | Records | Annotated slots | Projected slots | Projected tokens |
|---|---:|---:|---:|---:|
| bn-BD train | 11,166 | 11,061 | 11,061 | 34,005 |
| bn-BD dev | 2,002 | 1,990 | 1,990 | 6,032 |
| bn-BD test | 2,974 | 2,811 | 2,811 | 8,650 |
| en-US train | 11,166 | 11,117 | 11,117 | 25,620 |
| en-US dev | 2,002 | 1,989 | 1,989 | 4,524 |
| en-US test | 2,974 | 2,815 | 2,815 | 6,550 |
| **Total** | **32,284** | **31,783** | **31,783** | **85,381** |

The audit also identified 5,273 redundant standalone metaspace token positions under the conditional rule described above.

### Reported structural checks

| Check | Result |
|---|---:|
| Annotation reconstruction failures | 0 |
| Invalid tokenizer offsets | 0 |
| Uncovered ordinary non-whitespace characters | 0 |
| Multiply covered ordinary non-whitespace characters | 0 |
| Slots without projected tokens | 0 |
| Tokens crossing slot boundaries | 0 |
| Token-label conflicts | 0 |
| Noncontinuous slot sequences | 0 |
| Invalid BIO transitions under the audit's effective-token sequence | 0 |
| Exceptions reported | 0 |

**Structural BIO projection audit: PASS** for the checks implemented in the Kaggle script.

### Interpretation and limitations

This pass confirms that the implemented projection procedure assigned tokens to all 31,783 annotated slots and passed its offset, coverage, conflict, continuity, and BIO-transition checks. The character-coverage check excludes Unicode categories beginning with `C`, and the redundant-metaspace rule is specific to the observed XLM-R offset behavior. These choices require explicit preservation and accounting in any final data-preparation implementation.

No model training was performed, no training artifacts were created, no dataset files were modified, and no application/source code was changed during this follow-up audit.

## 11. Initial BIO round-trip audit and decoder correction

An initial BIO round-trip attempt reported 1,943 BIO decode errors and 702 record-level span/value mismatches. Investigation identified a decoder implementation flaw: it traversed tokenizer positions that had been excluded from the effective content-token sequence, allowing redundant metaspace/special positions to interrupt BIO sequences.

Those initial mismatch counts are superseded by the corrected character-first audit in Section 12. They are retained here for audit traceability and must not be interpreted as dataset annotation failures.

## 12. Corrected character-first BIO validation

The corrected Kaggle cell derives character-level slot membership from the parsed source annotations, projects token labels from that character-level representation, and decodes only the ordered effective content-token sequence. Special and redundant metaspace positions are excluded from BIO sequence decoding under the tested selection rule.

### Results

| Locale / split | Records | Source slots | Decoded slots | Exact span/value record matches | Redundant metaspace tokens |
|---|---:|---:|---:|---:|---:|
| bn-BD train | 11,166 | 11,061 | 11,061 | 11,166 / 11,166 | 3,200 |
| bn-BD dev | 2,002 | 1,990 | 1,990 | 2,002 / 2,002 | 555 |
| bn-BD test | 2,974 | 2,811 | 2,811 | 2,974 / 2,974 | 854 |
| en-US train | 11,166 | 11,117 | 11,117 | 11,166 / 11,166 | 456 |
| en-US dev | 2,002 | 1,989 | 1,989 | 2,002 / 2,002 | 79 |
| en-US test | 2,974 | 2,815 | 2,815 | 2,974 / 2,974 | 129 |
| **Total** | **32,284** | **31,783** | **31,783** | **32,284 / 32,284** | **5,273** |

**Global BIO decode errors: 0.**  
**Exact span/value mismatches: 0.**  
**Mismatch examples: none.**

All programmed acceptance checks passed:

- record and source-slot counts;
- decoded-slot counts;
- exact span/value record matches;
- source annotation reconstruction;
- no overlapping source slots;
- valid tokenizer offsets;
- no slots without effective tokens;
- no token crossing a slot boundary;
- no token-label conflicts;
- no BIO decoding errors;
- no uncovered ordinary slot characters;
- no multiply covered ordinary slot characters.

**Corrected character-first validation: PASS** for the implemented checks across all 32,284 records and 31,783 slot instances.

### Unicode format-control accounting

- Format controls inside annotated slot values: **19**.
- Format controls not represented by tokenizer offsets: **19**.
- Bengali training: **14**.
- Bengali test: **5**.
- Bengali development and all English splits: **0**.
- The reported examples are U+200C ZERO WIDTH NON-JOINER and U+200D ZERO WIDTH JOINER.

These codepoints remain present in the source dataset. Their lack of tokenizer offset representation is an explicit alignment limitation. They must not be silently deleted or normalized in the source data. The ordinary-character coverage checks do not imply complete coverage of every Unicode codepoint.

### Qualification boundary

The corrected result is a successful character-first label-projection and effective-token BIO round-trip consistency audit under the tested tokenizer-offset assumptions. It confirms that the corrected implementation reconstructs all 31,783 annotated slot instances and matches source spans and values in all 32,284 records.

This is stronger than the earlier structural-only checks, but it is not an external human review of the annotations or a wholly independent gold-standard evaluation. The source annotation spans and tokenizer offsets remain the underlying reference inputs. The 19 unrepresented format controls require an explicit policy decision before finalizing production preprocessing or training-label behavior.

No dataset files were modified. No model training was started. No training artifacts were created. No application/source code was changed.
