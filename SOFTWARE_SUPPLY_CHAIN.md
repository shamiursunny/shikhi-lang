# Software Supply Chain and Third-Party Rights

**Reviewed:** 18 December 2026  
**Applies to:** Shikhi 0.3.0 repository, installation and model-development workflows

## 1. Purpose

Shikhi depends on third-party software, model repositories, datasets, conversion tools and optional inference runtimes. Each component can have separate licences, security advisories, compatibility requirements and usage restrictions.

The Shikhi repository licence does not grant rights to third-party packages, base models, datasets or generated artefacts.

## 2. Shikhi repository licence

The repository currently contains a proprietary, all-rights-reserved licence. It is not an OSI-approved open-source licence. Public visibility of the GitHub repository does not grant permission to copy, modify, redistribute, sublicense or commercially use Shikhi.

Before distributing a copy or incorporating Shikhi into another product, obtain the permission required by the repository licence. Do not replace or weaken the licence as part of compliance documentation work.

## 3. Python dependencies

The package metadata defines optional dependency groups, including:
- training: PyTorch, Transformers, PEFT, Datasets and Accelerate;
- quantisation: BitsAndBytes;
- low-bit CPU inference: llama-cpp-python;
- development: build and pytest.

The actual installed dependency graph varies by Python version, operating system, accelerator, extras and resolver outcome. The package's declared dependency list is not a complete inventory of every transitive dependency in a particular installation.

For each release:
1. Resolve and test dependencies in clean environments.
2. Record exact versions used for validation.
3. Review direct and transitive dependency licences.
4. Monitor security advisories and end-of-life versions.
5. Pin a reproducible environment for supported deployment configurations.
6. Avoid unreviewed dependency substitutions or installing packages with `--no-deps` as a general user instruction.
7. Keep credentials and private package indexes out of public logs.

## 4. Models and datasets

For each base model, adapter, tokenizer, dataset and quantised artefact, record:
- publisher and immutable model/dataset identifier;
- version or commit;
- licence and model card/dataset card;
- intended-use restrictions and acceptable-use policy;
- attribution and redistribution obligations;
- training and fine-tuning permissions;
- commercial-use restrictions;
- provenance and download date;
- known security or safety advisories.

Do not assume that a model is open source because its weights are downloadable. Do not assume a dataset is suitable for training because it is accessible from a public hub.

## 5. SBOM and provenance

A software bill of materials (SBOM) identifies software components and versions in a build or release. It should be generated for a defined release artifact and environment, preferably in a recognised format such as SPDX or CycloneDX.

**Current repository finding:** no generated SBOM was identified in the repository tree reviewed on 18 December 2026. This document does not claim that an SBOM has been produced or that dependency vulnerabilities have been scanned.

Recommended future release process:
- generate an SBOM from the exact build/install environment;
- include direct and transitive dependencies;
- record package name, version, supplier and licence where available;
- scan dependencies against maintained vulnerability databases;
- review findings and document accepted exceptions;
- retain the SBOM with release artefacts;
- regenerate after dependency or build changes.

## 6. Secure development and release integrity

Recommended controls:
- protect the default branch and require review for material changes;
- run tests on supported Python versions;
- use least-privilege GitHub Actions permissions;
- pin third-party GitHub Actions to immutable commit SHAs where practical;
- avoid storing secrets in source control or build logs;
- review dependency updates and lockfile changes;
- publish release notes and known limitations;
- retain reproducible build and validation records;
- provide a private vulnerability-reporting path;
- assess provenance and integrity of downloaded model and dataset artefacts.

## 7. Vulnerability response

See [SECURITY.md](SECURITY.md) for the reporting and response process. The EU Cyber Resilience Act may impose specific obligations on manufacturers and, separately, open-source software stewards. Applicability depends on the product, role, market and statutory definitions. Shikhi must not assume that it is exempt or covered without legal analysis.

Official reference:
- [EU Cyber Resilience Act — Regulation (EU) 2024/2847](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R2847)

## 8. Relevant resources

- [SPDX specifications](https://spdx.dev/)
- [CycloneDX](https://cyclonedx.org/)
- [OpenSSF Best Practices](https://bestpractices.coreinfrastructure.org/)
- [GitHub dependency review](https://docs.github.com/en/code-security/supply-chain-security/understanding-your-software-supply-chain/about-dependency-review)
- [GitHub Dependabot alerts](https://docs.github.com/en/code-security/dependabot/dependabot-alerts/about-dependabot-alerts)

## 9. Important limitation

This document records policy and recommended controls. It does not mean that Shikhi currently generates an SBOM, scans all dependencies, signs releases, performs continuous vulnerability monitoring or has completed a third-party software audit.
