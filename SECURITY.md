# Security Policy

## Supported versions

Security fixes should normally target the latest maintained release and the current default branch. Shikhi 0.3.0 is the current documented release at the time this policy was reviewed.

Older versions may not receive security fixes. Users should upgrade only after checking compatibility and release notes.

## Reporting a vulnerability

**Please do not publish exploitable vulnerability details in a public GitHub issue, discussion or pull request.**

Preferred route:
1. Check the repository's GitHub **Security** tab for a private vulnerability-reporting option. If private vulnerability reporting is enabled, use it.
2. If that option is not available, use a private contact method explicitly published by the maintainer, if one is available. Do not send exploit details through a public issue. If no private reporting route is published, the maintainer should enable GitHub private vulnerability reporting before advertising a supported disclosure channel.

A useful report includes:
- affected version, commit or branch;
- affected operating system and Python version;
- dependency versions and relevant configuration;
- clear reproduction steps or a minimal proof of concept;
- expected and actual behaviour;
- potential impact and any known mitigations.

Do not include real credentials, private datasets, personal data or third-party confidential information. Use synthetic examples.

## What to report

Examples include:
- arbitrary code execution or unsafe file handling;
- path traversal, unintended file overwrite or data exposure;
- secret or credential leakage;
- insecure network/provider handling;
- dependency or build-chain compromise;
- privilege escalation or bypass of intended safety boundaries;
- vulnerabilities in release or update mechanisms.

Reports about model quality, hallucinations, bias or harmful outputs are also important, but should be identified as AI safety or quality issues rather than assumed to be software security vulnerabilities.

## Response process

The maintainer should:
1. acknowledge receipt when reasonably possible;
2. assess reproducibility, severity, affected versions and exploitability;
3. coordinate a fix or mitigation;
4. prepare a security advisory when appropriate;
5. release a fix and document affected versions;
6. coordinate public disclosure with the reporter where practical;
7. assess any legal or contractual incident-reporting obligations.

No fixed response or remediation SLA is promised by this policy. Statutory notification deadlines, where applicable, take precedence over this voluntary process.

## Safe harbour and scope

Please make a good-faith effort to avoid privacy violations, service disruption, data destruction, persistence or access to information that is not yours. Stop testing and report the issue if you encounter sensitive data.

This policy does not authorise testing of third-party services, model providers, dataset hosts or infrastructure that you do not own or have permission to test.

## Current implementation status

This policy documents the intended disclosure process. It does not establish that GitHub private vulnerability reporting is enabled, that a dedicated security response team exists, or that a formal incident-response SLA has been adopted. The maintainer should enable and periodically verify the repository's private reporting settings.
