# Responsible AI Development with Shikhi

**Reviewed:** 18 December 2026  
**Applies to:** Shikhi 0.3.0 and workflows built with it  
**Status:** development guidance; not a safety certification or legal opinion

## 1. Purpose and boundary

Shikhi provides commands for data preparation, existing-model fine-tuning, evaluation, inference and model-artifact workflows. It does not certify the quality, safety, fairness, security or legal suitability of a model produced by those workflows.

Responsibility depends on the actual system, intended use, data, model, operator and jurisdiction. A local command-line tool does not make every downstream application low-risk.

## 2. Define intended use before training

For each model or AI application, document:
- intended purpose and target users;
- foreseeable misuse and out-of-scope uses;
- deployment environment and affected people;
- whether the system influences decisions about people;
- whether the domain is consequential or regulated;
- expected human review and escalation;
- known limitations and prohibited uses;
- owner responsible for monitoring and incident response.

Do not deploy a model into a consequential workflow solely because it trains successfully or produces plausible responses.

## 3. Risk assessment

At minimum, assess:
- physical, financial, psychological and societal harm;
- discrimination, representational gaps and unequal error rates;
- privacy leakage, memorisation and re-identification;
- security threats, prompt injection and malicious input;
- hallucination, unsupported claims and overconfidence;
- automation bias and inadequate human review;
- misuse, harmful content and foreseeable abuse;
- reliability under distribution shift and out-of-domain inputs.

Where a system is intended for employment, education, healthcare, finance, insurance, housing, essential services, law enforcement or other high-impact decisions, pause deployment until the relevant sector and AI laws, risk controls and independent review have been assessed.

## 4. Data and model evaluation

A successful training run proves that a training procedure executed; it does not prove that the model learned the intended task.

Recommended minimum evaluation:
1. Use representative, lawful, documented data.
2. Keep a held-out test set that is not used for training or model selection.
3. Evaluate performance across relevant subgroups where lawful and appropriate.
4. Test edge cases, ambiguous requests, out-of-distribution inputs and adversarial prompts.
5. Evaluate privacy leakage and memorisation risks.
6. Record model failures, confidence limitations and known biases.
7. Have qualified humans review outputs for the intended context.
8. Repeat tests after material changes to data, model, prompts, dependencies or deployment.

Shikhi's built-in `quiz` command reports exact-match and whitespace-token F1 metrics. These are simple text-overlap measures. They do not establish semantic correctness, factuality, fairness, safety, robustness or legal compliance. Small datasets and a single successful smoke test cannot establish generalisation.

## 5. Human oversight

For consequential use:
- identify a responsible human decision-maker;
- provide a meaningful way to review and challenge model output;
- ensure the reviewer has sufficient expertise, information and authority;
- allow decisions to be paused, overridden or escalated;
- do not treat a human click-through as meaningful oversight;
- record important interventions and reasons where lawful;
- tell affected people when required by applicable law.

A model should support rather than silently replace a legally required human decision-maker.

## 6. Transparency and generated content

Tell users and affected people when they are interacting with AI or receiving AI-generated content where applicable law, context or fairness requires it.

Do not remove, falsify or intentionally obscure provenance, watermarking or generated-content labels. Before distributing generated text, images, audio or video, check applicable labelling rules, platform requirements and rights of people depicted or imitated.

Examples of jurisdiction-specific rules include:
- EU AI Act Article 50 transparency obligations, subject to scope and applicable dates;
- China's Measures for Labelling AI-Generated Synthetic Content, effective 1 September 2025, for covered network information service providers;
- sector-specific and consumer-protection requirements in the deployment jurisdiction.

A local Shikhi workflow does not automatically satisfy those rules. See [COMPLIANCE.md](COMPLIANCE.md).

## 7. Model documentation

For every model released or deployed beyond experimentation, prepare a model card or equivalent record containing:
- model name, version and immutable identifier;
- base model and licence;
- intended and excluded uses;
- training dataset provenance and permissions;
- training configuration and hardware;
- evaluation methods, data and results;
- subgroup and robustness limitations;
- privacy and security considerations;
- known failure modes and mitigations;
- human-oversight requirements;
- release date, owner and change history.

Do not claim that a model is “safe”, “unbiased”, “accurate”, “compliant” or “production-ready” without evidence appropriate to the claim and deployment context.

## 8. Monitoring and incident handling

A deployer should monitor:
- quality and drift;
- harmful or discriminatory outputs;
- privacy and security incidents;
- misuse and unexpected user behaviour;
- feedback, complaints and appeal outcomes;
- dependency, model and provider changes.

Define a rollback or shutdown procedure before deployment. Preserve only the records necessary for investigation and legal obligations, and protect them appropriately.

## 9. Relevant frameworks

These can help structure a voluntary risk-management process but do not replace law:
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)
- [NIST Generative AI Profile](https://www.nist.gov/itl/ai-risk-management-framework/generative-artificial-intelligence-profile)
- [ISO/IEC 42001 — AI management systems](https://www.iso.org/standard/81230.html)
- [OECD AI Principles](https://oecd.ai/en/ai-principles)

## 10. Important limitation

Shikhi 0.3.0 does not currently provide a complete AI risk classifier, fairness audit, privacy audit, safety evaluation suite, human-oversight mechanism, content watermarking system or regulatory compliance engine. This document describes responsible development practices; it does not imply those controls are implemented in the interpreter.
