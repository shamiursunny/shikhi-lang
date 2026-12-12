# Shikhi 0.3.0 — Kaggle inference diagnostic report

**Run date:** 2026-12-12  
**Project:** Shikhi 0.3.0  
**Base model:** `distilgpt2`  
**Adapter:** `kaggle_shikhi_gpu_output`  
**Tokenizer:** GPT-2 tokenizer  
**LoRA configuration:** rank 8, alpha 16, dropout 0.05, target module `c_attn`, task type `CAUSAL_LM`  
**Dataset size reported for the training run:** 3 examples  
**Status:** Diagnostic evidence recorded; training quality is not established.

## Executive summary

The adapter loads successfully and changes the model's logits by a small, non-zero amount. However, in the five-prompt greedy-generation comparison performed on 2026-12-12, the base DistilGPT2 model and the Shikhi-adapted model produced exactly identical decoded continuations for every prompt.

These results establish adapter activation at the logits level, but they do **not** establish meaningful learning, improved answer quality, or generalization.

No root cause has been confirmed. The training dataset, preprocessing, labels, collator, optimizer configuration, and loss history still need to be audited before changing or rerunning training.

## 1. Diagnostic sequence and results

### 1.1 Initial standalone generation observation

An earlier inference run reported:

- Input tokens: 5
- Generated tokens: 40
- Generated token IDs: token ID `198` repeated 40 times
- Decoded continuation: newline characters only

For the GPT-2 tokenizer used in this run, token ID `198` decodes to a newline. This was an unsuccessful answer-generation result.

A later paired base-versus-adapter test generated ordinary (although repetitive and low-quality) text from both models. The difference between these runs has not yet been explained. The exact prompt, model state, generation arguments, and inference code path from the initial run should be compared with the later paired test.

### 1.2 Adapter configuration and files

The adapter directory contained:

- `adapter_config.json`
- `adapter_model.safetensors`
- `README.md`
- `shikhi_model.json`
- `tokenizer.json`
- `tokenizer_config.json`

Relevant adapter configuration values:

| Setting | Observed value |
|---|---|
| Base model | `distilgpt2` |
| PEFT type | `LORA` |
| Task type | `CAUSAL_LM` |
| Rank (`r`) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | `c_attn` |
| Transformer blocks with LoRA weights | 6 |
| Inference mode | true |
| PEFT version | 0.21.2 |
| `fan_in_fan_out` | true |
| EOS token | `<|endoftext|>` |
| EOS token ID | 50256 |
| PAD token | `<|endoftext|>` |
| PAD token ID | 50256 |

### 1.3 LoRA tensor inspection

All six transformer blocks contained `lora_A` and `lora_B` tensors.

Observed tensor shapes:

- `lora_A`: (8, 768)
- `lora_B`: (2304, 8)

Observed standard-deviation ranges across the six blocks:

- `lora_A`: approximately 0.020679 to 0.020851
- `lora_B`: approximately 0.00019990 to 0.00019998

The tensors are non-zero. The small `lora_B` magnitudes warrant investigation alongside the training loss and effective adapter contribution, but their magnitude alone does not prove that training failed.

### 1.4 Base-versus-adapter greedy generation

Both models were loaded from the same `distilgpt2` base checkpoint. The adapter was loaded using PEFT. Both were evaluated with greedy decoding (`do_sample=False`) and `max_new_tokens=50`.

All five decoded continuations were identical:

| Prompt | Base vs. adapter |
|---|---|
| What is artificial intelligence? | Identical |
| What is machine learning? | Identical |
| What is Python programming? | Identical |
| What is a computer? | Identical |
| Explain neural networks. | Identical |

The base model's outputs were repetitive and in some cases self-referential. The adapter did not visibly improve these outputs in this test.

Identical greedy outputs do not prove identical probability distributions. The earlier logit comparison is therefore relevant.

### 1.5 Logit-level comparison

For the prompt:

`Question: What is artificial intelligence?\nAnswer:`

the following values were measured:

| Metric | Result |
|---|---:|
| Maximum absolute logit difference | 0.02681732177734375 |
| Mean absolute logit difference | 0.008517629466950893 |
| Difference L2 norm | 7.200225353240967 |
| Base logits L2 norm | 48335.50390625 |
| Relative difference (difference norm / base logits norm) | 0.00014896348875481635 |
| Relative difference as a percentage | 0.014896% |
| Maximum next-token probability difference | 0.0009884238243103027 |
| Base top-token probability | 0.1648435890674591 |
| Adapter top-token probability | 0.1658320128917694 |

Both models selected token ID `35941` (` Artificial`) as the next token.

**Interpretation:** The adapter changes logits and the next-token probability distribution, so it is not wholly inactive in this test. The argmax token remains unchanged. The measured difference is small relative to the base logits norm, but that ratio is not a direct measure of answer quality or learning effectiveness.

## 2. Evidence-based status

| Capability | Status | Evidence |
|---|---|---|
| Base model loading | Passed | DistilGPT2 loaded and generated text |
| Adapter artifact creation | Reported passed | Adapter files were present |
| Adapter reload | Passed | PEFT loaded the saved adapter |
| LoRA tensor presence | Passed | A/B tensors found in all six blocks |
| Non-zero adapter contribution | Passed | Non-zero logit and probability differences |
| Text generation execution | Passed in paired tests | Both models generated continuations |
| Stable inference behavior across runs | Not established | Initial newline-only result differs from later paired tests |
| Greedy output improvement | Not demonstrated | Five prompts produced identical decoded outputs |
| Meaningful learning | Not verified | No held-out quality evidence |
| Generalization | Not verified | No controlled held-out benchmark |
| Training correctness | Not audited | Original preprocessing, labels, collator and loss history not yet reviewed |

## 3. What these results do and do not establish

### Established

1. The saved adapter can be loaded on top of DistilGPT2.
2. The adapter contains non-zero LoRA tensors.
3. The adapter changes logits for the tested prompt.
4. The five tested greedy-generation outputs are identical between base and adapted models.
5. The base model itself produces repetitive outputs for these prompts.

### Not established

1. That the adapter learned the intended task.
2. That the adapter improves answer quality.
3. That the adapter generalizes to unseen examples.
4. That the training labels and loss masking were correct.
5. That the training run converged appropriately.
6. That the initial newline-only inference result has the same cause as the later unchanged greedy outputs.

The reported three-example training set is too small to support a general question-answering capability claim. It is suitable only as a smoke-test-sized dataset, not as evidence of broad task learning.

## 4. Required follow-up investigation

Preserve the existing adapter as a diagnostic artifact. Do not overwrite it during investigation.

Recommended order:

1. **Reproduce inference deterministically.** Record the exact prompt, tokenizer source, model revision, adapter path, attention mask, generation parameters, and output token IDs for both the original and adapted model.
2. **Audit the training examples.** Record the exact three source examples and their rendered training strings.
3. **Audit tokenization and labels.** Inspect input IDs, attention masks, label IDs, truncation, padding, and whether padding and prompt-only positions are masked with `-100` as intended for the chosen objective.
4. **Audit the data collator.** Confirm that it preserves the intended labels and attention masks.
5. **Review training configuration and loss.** Record learning rate, optimizer, effective batch size, gradient accumulation, epochs, seed, trainable parameter count, initial/final training loss, and validation loss if available.
6. **Measure adapter contribution by layer.** Compare base and adapted hidden states/logits and inspect effective LoRA updates, not just the raw A/B tensor magnitudes.
7. **Run controlled evaluation.** Use a fixed, held-out set with task-appropriate metrics and human review. Compare base and adapted models on exactly the same prompts.
8. **Only then plan a corrected training run.** Save it to a new output directory and retain the 0.3.0 adapter for reproducibility.

## 5. Artifacts and information still needed

The following have not yet been supplied for this report:

- Original Kaggle notebook or complete training cell
- Exact three training records
- Dataset preprocessing/tokenization code
- Label construction and masking code
- Data collator implementation
- Trainer/TrainingArguments configuration
- Full training log and loss progression
- Exact prompt and generation code from the initial newline-only run
- Evaluation dataset and held-out results

## 6. Release and communication note

This report records one maintainer-run Kaggle experiment. It is not a release certification, benchmark, or proof of production readiness.

Do not describe Shikhi 0.3.0 as having demonstrated successful question-answering fine-tuning based on these results. The accurate statement is:

> Shikhi 0.3.0 successfully loads its DistilGPT2 LoRA adapter and the adapter produces measurable logit changes. In the recorded five-prompt greedy-generation test, however, adapted outputs were identical to the base model. Meaningful learning and generalization remain unverified pending a training-pipeline audit and controlled evaluation.

---

**Report prepared from the Kaggle outputs supplied on 2026-12-12.** No model weights or existing source files were modified as part of recording this report.
