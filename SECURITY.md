# Security policy

## Reporting a vulnerability

Please report privately to the maintainer via [shamiur.com](https://shamiur.com) or GitHub's private vulnerability reporting on this repository. Do not open a public issue for security problems. Include the version (`shikhi --version`), a minimal `.ai` program or input, and the impact you expect.

## Threat model

Shikhi runs programs **you** write against data and models **you** choose. Treat a `.ai` file like a script: a live run trains models, downloads from the network and writes files. The safeguards below limit damage from mistakes and untrusted *inputs*; they do not make untrusted *programs* safe.

| Risk | Control |
|---|---|
| Writing outside the project | Output paths must be relative, contain no `..`, and resolve (after symlinks) inside the working directory |
| Clobbering files | Every writer refuses to overwrite; files are written atomically (temp file + hard-link publish) |
| Oversized or hostile datasets | Size and row limits; UTF-8 and structure validation before use |
| Command injection | External tools are run with argument lists, never a shell; output filenames must end in `.gguf`; timeouts apply |
| Credential leakage | Keys only from environment variables; never logged, stored or sent to non-HTTPS endpoints |
| Hostile model-provider responses | HTTPS only, bounded size and retries, strict JSON handling; generated data/programs are written but never executed |
| Tampered artifacts | `publish` writes SHA-256 manifests for later verification |

## Known limits

- `agent` sends your topic and mission to a third-party service; do not use it with confidential text. The default `pollinations` provider needs no key and offers no confidentiality guarantee.
- Hugging Face models and datasets are third-party code and data. Pin a `revision`, review licences, and do not load untrusted checkpoints. Pickle-based checkpoints can execute code when loaded by PyTorch.
- `--plan` reads local data files.
- Dependency vulnerabilities in the optional ML stack are outside Shikhi's control; CI runs `pip-audit` on the core and train extras weekly.

## Supported versions

Only the latest release receives fixes.
