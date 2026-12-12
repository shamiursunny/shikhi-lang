# SentNoB dataset audit and cleaning qualification

Audit date: 2026-12-13  
Project: Shikhi  
Repository branch: `docs/shikhi-result-50-ddp-production-qualification-2026-12-12`  
Scope: documentation and dataset qualification only. No Shikhi implementation code changed. No training was run.

## Executive decision

**Status: HOLD for commercial training.**

The SentNoB-derived dataset passed the exact-normalized-input split-integrity checks after cleaning. This is a structural qualification result only. It does not establish commercial reuse rights, full provenance, source/document-level independence, or annotation correctness.

Do not add SentNoB to the commercial training pool and do not train on it until its rights and provenance are clarified with the original rights holders.

## Source and provenance findings

The source paper identifies SentNoB as a Bengali sentiment dataset of public comments on news articles and YouTube videos, collected across 13 domains. It describes three annotators per item, majority voting, and a reported Fleiss' kappa of 0.53 (moderate inter-annotator agreement).

Primary references:

- Paper / ACL Anthology: https://aclanthology.org/2021.findings-emnlp.278/
- Original author repository: https://github.com/KhondokerIslam/SentNoB
- Hugging Face dataset card: https://huggingface.co/datasets/khondoker/SentNoB

The original GitHub repository README identifies the authors, paper, data fields and Kaggle download location. A root-level `LICENSE` file was not found during this audit. The Hugging Face dataset card metadata currently declares `cc-by-nd-4.0`.

This is a rights ambiguity, not a commercial clearance:
- The wrapper/aggregator's own licence cannot grant rights that the upstream source did not grant.
- CC BY-ND 4.0 is not equivalent to an unrestricted Apache/MIT licence. Its application to dataset transformations and downstream model training/weights requires a rights assessment.
- The original paper describes comments collected from social platforms. Public availability alone does not establish every necessary copyright, platform-terms, privacy or commercial training permission.

Required before commercial use:
1. Obtain written clarification from the original authors/rightsholders that commercial ML training is permitted.
2. Clarify whether cleaning, normalization, relabeling, split generation, redistribution of derived datasets, and distribution/use of trained model weights are permitted.
3. Establish source-platform terms and any relevant privacy/PII constraints.
4. Preserve the written permission, attribution requirements and source/version identifiers in the dataset manifest.

Until then, SentNoB remains quarantined. This document is a technical audit, not a legal opinion.

## Original split audit

The source files contained 15,728 records:
- Train: 12,575
- Validation: 1,567
- Test: 1,586

The initial cross-split audit found:
| Comparison | Shared normalized inputs | Inputs with conflicting labels |
|---|---:|---:|
| Train vs validation | 351 | 28 |
| Train vs test | 361 | 36 |
| Validation vs test | 54 | 8 |

The original splits were rejected for evaluation because identical inputs crossed split boundaries and some repeated inputs had inconsistent sentiment labels.

## Cleaning procedure and results

The Kaggle cleaning process:
1. Combined all three source splits.
2. Normalized inputs by trimming and collapsing whitespace.
3. Grouped records by normalized input.
4. Excluded every normalized-input group containing more than one distinct label.
5. Retained one representative record for each remaining unambiguous normalized input.
6. Used `train_test_split` with `random_state=42` to create an 80/10/10 candidate split.
7. Wrote model-facing JSONL files and a cleaning manifest/conflict report under `/kaggle/working/shikhi_sentnob_audit`.

Results:
| Metric | Count |
|---|---:|
| Original records | 15,728 |
| Unique normalized inputs | 13,602 |
| Conflicting normalized inputs | 184 |
| Rows in conflicting groups, excluded | 389 |
| Unambiguous unique inputs retained | 13,418 |
| Additional duplicate rows removed from unambiguous groups | 1,921 |
| Final retained records | 13,418 |

The 1,921 figure counts duplicate rows removed from otherwise unambiguous groups. It does not include the 389 rows excluded because their input group had conflicting labels. Total excluded rows: 2,310.

## Candidate split results

Seed: `42`. Split method: two-stage shuffled random split after exact normalized-input grouping.

| Split | Rows | Positive | Negative | Neutral |
|---|---:|---:|---:|---:|
| Train | 10,734 | 4,424 | 3,780 | 2,530 |
| Validation | 1,342 | 587 | 447 | 308 |
| Test | 1,342 | 568 | 445 | 329 |
| **Total** | **13,418** | **5,579** | **4,672** | **3,167** |

Labels are the Bengali strings:
- `ইতিবাচক`: positive
- `নেতিবাচক`: negative
- `নিরপেক্ষ`: neutral

## Final integrity check

The user-provided Kaggle output reported:

| Check | Result |
|---|---:|
| Train rows / unique inputs / unique pairs | 10,734 / 10,734 / 10,734 |
| Validation rows / unique inputs / unique pairs | 1,342 / 1,342 / 1,342 |
| Test rows / unique inputs / unique pairs | 1,342 / 1,342 / 1,342 |
| Train-validation shared inputs | 0 |
| Train-test shared inputs | 0 |
| Validation-test shared inputs | 0 |
| Conflicting labels across candidate splits | 0 |
| Missing normalized inputs | 0 |
| Missing outputs | 0 |

This confirms exact normalized-input isolation and label consistency in the generated candidate files. It does not establish paraphrase-level, source-document-level, author-level or event-level independence. No such broader leakage audit has been completed.

## Candidate file fingerprints

SHA-256 values reported by Kaggle:

| File | SHA-256 |
|---|---|
| `train.jsonl` | `04d02c43e86734ec9acdb6ee5a9069d57e489d72462ee511265e642164c75b1f` |
| `validation.jsonl` | `688a93f212b806264173f43aff28278298c1ccb5f0f0112e01376ce3645e4760` |
| `test.jsonl` | `72dcac853b2bc15ad9061200d7adf746e66d4779453e3688b9fe05e5cd8bc7b7` |

These hashes identify the generated files as reported in the Kaggle session. The JSONL data, conflict report and clean manifest were not committed to GitHub because commercial rights remain unresolved and the raw comments may carry third-party rights/privacy constraints. Preserve the artifacts in the controlled Kaggle workspace until rights are resolved.

## Dataset suitability and Shikhi integration

SentNoB is a three-class sentiment-classification corpus, not a general instruction-response corpus. It must not be silently merged into the existing DistilGPT2 instruction/output SFT pool.

If commercial rights are later cleared, evaluate it as a separate task:
- retain a source/provenance manifest;
- perform broader near-duplicate and source-group leakage checks;
- review annotation ambiguity and text quality;
- define a classification-compatible target format and evaluation protocol;
- report accuracy, macro-F1, per-class precision/recall/F1 and a confusion matrix;
- compare the base model and adapted model on the same held-out examples.

No Shikhi training code or model architecture was changed for this audit. The existing DistilGPT2 + LoRA approach remains unchanged. Production readiness remains **NOT CERTIFIED**.

## Next actions

1. Keep SentNoB quarantined pending written commercial-use clarification.
2. Continue auditing other candidate datasets independently, including source-level licences and provenance.
3. Prefer a commercially cleared, well-documented Bengali/English instruction-response dataset for the next SFT candidate.
4. Keep monolingual text, parallel text and instruction-response data in separate pipelines.
5. Do not begin representative Shikhi training until the dataset rights gate, data-quality gate and leakage checks pass.
