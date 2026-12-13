# Shikhi MASSIVE XLM-RoBERTa Tokenizer Qualification

**Audit date:** 2026-12-13  
**Repository:** `shamiursunny/shikhi-lang`  
**Status:** Tokenizer/offset compatibility passed for the tested baseline dataset; NLU model performance is not evaluated.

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

**XLM-R aggregate slot boundary alignment:** 32,983 / 32,983 (100%).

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
**mBERT aggregate slot boundary alignment:** 32,983 / 32,983 (100%).

## 5. Structural checks

The full-dataset audit reported the following for both tokenizers across all six files:

| Check | XLM-RoBERTa | mBERT |
|---|---:|---:|
| Annotation reconstruction errors | 0 | 0 |
| Invalid tokenizer offsets | 0 | 0 |
| Non-monotonic offset starts | 0 | 0 |
| Annotated slot boundaries exactly aligned | 32,983 / 32,983 | 32,983 / 32,983 |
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
- BIO-label projection correctness or label-transition validity;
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
