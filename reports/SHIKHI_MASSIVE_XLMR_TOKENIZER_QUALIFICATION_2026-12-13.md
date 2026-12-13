# Shikhi MASSIVE XLM-RoBERTa Tokenizer Qualification

**Audit date:** 2026-12-13  
**Repository:** `shamiursunny/shikhi-lang`  
**Status:** Tokenizer/offset compatibility and the current structural BIO projection audit passed for the tested baseline dataset. Independent BIO span reconstruction and NLU model performance remain unevaluated.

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

## 8. Limitations and required next qualification

The audit does not establish:

- intent classification accuracy, macro-F1, or per-intent performance;
- slot-filling precision, recall, or F1;
- independent exact reconstruction of original character-level slot spans from projected BIO labels;
- cross-lingual transfer quality or fairness between Bengali and English;
- robustness to text outside this dataset;
- model memory, throughput, GPU/TPU training behavior, or deployment readiness.

The next data-pipeline qualification should generate BIO labels from the character spans and verify token coverage, no conflicting labels, no lost slots, and consistent global label mappings. Model training should remain a separate, explicitly approved stage after that audit.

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
- These characters remain present in the original dataset strings. At least two observed examples place ZWNJ or ZWJ inside an annotated `music_genre` slot value.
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

This pass confirms that the implemented projection procedure assigned tokens to all 31,783 annotated slots and passed its offset, coverage, conflict, continuity, and BIO-transition checks. It is a structural qualification result, not an independent proof that every projected BIO sequence reconstructs the exact original character-level slot span.

The projection and transition checks share the same token-selection assumptions. In particular, the audit's character-coverage check excludes Unicode categories beginning with `C`, and the redundant-metaspace rule is specific to the observed XLM-R offset behavior. These choices require careful preservation and explicit accounting in any final data-preparation implementation.

No model training was performed, no training artifacts were created, no dataset files were modified, and no application/source code was changed during this follow-up audit.

## 11. BIO round-trip reconstruction audit

A further Kaggle audit processed all six baseline files with `FacebookAI/xlm-roberta-base` in fast-tokenizer mode. It decoded the projected BIO sequences back into slot spans and compared the resulting slot type, character span, and value against the source annotations.

### Results

| Locale / split | Records checked | Source slots | Decoded slots | Exact span/value record matches | BIO decode errors |
|---|---:|---:|---:|---:|---:|
| bn-BD train | 11,166 | 11,061 | 11,061 | 11,166 / 11,166 | 0 |
| bn-BD dev | 2,002 | 1,990 | 1,990 | 2,002 / 2,002 | 0 |
| bn-BD test | 2,974 | 2,811 | 2,811 | 2,974 / 2,974 | 0 |
| en-US train | 11,166 | 11,117 | 11,117 | 11,166 / 11,166 | 0 |
| en-US dev | 2,002 | 1,989 | 1,989 | 2,002 / 2,002 | 0 |
| en-US test | 2,974 | 2,815 | 2,815 | 2,974 / 2,974 | 0 |
| **Total** | **32,284** | **31,783** | **31,783** | **32,284 / 32,284** | **0** |

All programmed acceptance checks passed, including source reconstruction, offsets, slot/token alignment, BIO decoding, exact span comparison, exact value comparison, and ordinary slot-character coverage.

### Unicode format-control accounting

- Format controls found inside annotated slot values: **19**.
- Format controls without tokenizer coverage: **19**.
- Bengali training: 14.
- Bengali test: 5.
- Bengali development and all English splits: 0.

These 19 codepoints remain in the source dataset. Their lack of tokenizer coverage is an explicit limitation; they must not be silently deleted or normalized in the source data. The ordinary-character coverage acceptance check does not imply complete coverage of every Unicode codepoint.

### Interpretation and qualification boundary

The result is a successful **BIO round-trip reconstruction consistency audit under the tested projection and decoding implementation**. The audit reconstructed all 31,783 slot instances and matched source spans and values for all 32,284 records, with zero decoding errors.

The word "independent" in the Kaggle audit's heading should not be interpreted as an independent implementation of the original label-generation path: the projected labels and their decoded spans still depend on the same source annotations and tokenizer-offset assumptions. This round trip is valuable implementation validation, but it is not an external gold-standard verification.

A separate character-first validation is still recommended. It should construct per-codepoint slot membership directly from parsed source annotations, independently derive token-level labels from those character tags, and explicitly report every token/character disagreement, including format controls. This next audit is still a data-pipeline qualification step, not model training.

No dataset files were modified. No model training was started. No training artifacts were created. No application/source code was changed.