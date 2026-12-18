# Data Governance for Shikhi

**Applies to:** Shikhi 0.3.0 repository guidance  
**Reviewed:** 18 December 2026  
**Status:** user and maintainer guidance; not a legal certification

## 1. Purpose

AI development can involve personal information, confidential business data, copyrighted works, licensed datasets and information obtained from third-party services. The fact that a file can be loaded by Shikhi does not mean it is lawful to use for training.

Shikhi is a local workflow tool. The person or organisation deciding why and how a dataset is collected, prepared, used for training, evaluated, shared or retained is generally the first party that must assess its legal role and obligations. The maintainer's role depends on the actual processing the maintainer performs, not merely on authorship of the software.

## 2. Before loading a dataset

For every dataset, record at least:

| Field | What to record |
|---|---|
| Dataset name and version | Stable name, release/version or snapshot |
| Source | Original publisher, URL or internal source identifier |
| Collection/acquisition date | When the dataset was obtained |
| Owner/rightsholder | Person or organisation that controls the source, if known |
| Licence and terms | Exact licence name/version and relevant restrictions |
| Permitted purpose | Research, commercial use, redistribution, fine-tuning or other permitted uses |
| Personal data | Whether direct or indirect identifiers are present |
| Sensitive data | Health, biometric, financial, children's, employment or other protected information |
| Consent/lawful basis | Applicable permission, lawful basis, exception or other legal authority |
| Provenance evidence | Download record, licence copy, permission, notice or source manifest |
| Transformations | Cleaning, filtering, deduplication, redaction and split details |
| Retention/deletion | Retention period, deletion trigger and downstream copies |

If a material field is unknown, record it as unknown and resolve it before consequential or commercial use. Do not invent provenance or claim that a dataset is “public domain” merely because it is publicly accessible.

## 3. Personal and confidential information

Before processing personal information:
- identify the relevant jurisdiction and the legal role of each party;
- identify and document the lawful basis or other legal authority;
- provide required notices and respect data-subject rights;
- collect only information necessary for the stated purpose;
- avoid collecting sensitive or children's data unless specifically authorised and protected;
- set retention and deletion rules, including copies, checkpoints, exports and backups;
- apply appropriate access control, encryption, pseudonymisation or de-identification where suitable;
- assess international transfers and any required contractual or regulatory safeguards;
- assess whether training or model release could expose, memorise or reproduce personal information.

Removing names alone does not guarantee anonymisation. A model can memorise training examples, and a dataset can remain identifiable through combinations of fields.

Do not use confidential, customer, employee, patient, student or other restricted data in a third-party AI provider prompt unless the relevant permissions, contracts, security measures and transfer requirements have been checked.

## 4. External services and data transfers

The current Shikhi workflow may:
- download models or datasets from Hugging Face or another configured source;
- send a user-supplied topic or prompt to the selected provider through the `agent` command;
- rely on third-party model, dataset, package and inference-provider terms.

Before using an external service, check:
1. what information is transmitted;
2. which provider receives it and where it may be processed;
3. retention, training-use and deletion terms;
4. security and incident commitments;
5. data-processing terms and international transfer mechanisms where required;
6. whether the user is authorised to share the information.

The current README already warns that provider calls may transmit the supplied topic or prompt. This document expands that warning; it does not assert that Shikhi has a central telemetry or hosted data-processing service.

## 5. Copyright, database rights and dataset licences

A dataset's availability online is not proof that it is free to copy or use for machine learning. Check:
- copyright and database rights;
- licence scope, attribution and share-alike conditions;
- non-commercial restrictions;
- model-training or text/data-mining permissions and reservations;
- website/API terms and access restrictions;
- confidentiality and contractual obligations;
- jurisdiction-specific exceptions and opt-out mechanisms.

Keep a copy or stable reference to the terms that applied when the data was obtained. If the licence is unclear or prohibits the intended use, do not use the dataset until permission or qualified advice resolves the issue.

The same diligence applies to base models, tokenizers, adapters, quantised models and generated artefacts. A model's technical accessibility does not establish a right to use, modify, redistribute or commercially deploy it.

## 6. Data minimisation and safe handling

Recommended practices:
- use synthetic or properly licensed sample data for examples and tests;
- keep secrets, API keys and credentials out of datasets, notebooks, source files and model artefacts;
- remove unnecessary identifiers before training where lawful and technically appropriate;
- separate training, validation and test data;
- prevent test-set leakage;
- restrict access to raw datasets and generated model artefacts;
- avoid committing private datasets, personal data, logs or model checkpoints to Git;
- securely delete data when the purpose and retention period end, subject to legal holds and mandatory retention.

## 7. Dataset and training record

For each material training run, retain a manifest outside public source control containing:
- dataset source, version and licence;
- dataset fingerprint/hash and transformation history;
- lawful-use assessment and approval reference;
- personal-data and sensitive-data assessment;
- model identifier and model licence;
- training configuration and dependency versions;
- evaluation dataset and results;
- output artefact location and access controls;
- retention/deletion decision.

Shikhi's existing training metadata records some technical information, including dataset fingerprints and model configuration. It does not currently constitute a complete legal provenance or rights-management system.

## 8. Relevant legal references

The following are examples, not an exhaustive list:
- [Bangladesh Personal Data Protection Act 2026 (Act No. 63), official Gazette listing](https://www.dpp.gov.bd/bgpress/bangla/index.php/document/extraordinary_gazettes_monthly/2026-04-14)
- [EU GDPR, Regulation 2016/679](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng)
- [UK Data (Use and Access) Act 2025](https://www.legislation.gov.uk/ukpga/2025/18/contents)
- [India Digital Personal Data Protection Rules 2025, Gazette](https://www.meity.gov.in/static/uploads/2025/11/53450e6e5dc0bfa85ebd78686cadad39.pdf)
- [California AB 2013, training-data transparency](https://leginfo.legislature.ca.gov/faces/billTextClient.xhtml?bill_id=202320240AB2013)

See [COMPLIANCE.md](COMPLIANCE.md) for the jurisdiction register and commencement notes.

## 9. Important limitation

Shikhi does not currently verify dataset ownership, licence compatibility, consent, lawful basis, privacy notices, anonymisation, or legal permission to train. Users must perform those checks. This guidance is not legal advice.
