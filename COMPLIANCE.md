# Global AI and Software Compliance Register

**Project:** Shikhi (শিখি), version 0.3.0  
**Review date:** 18 December 2026  
**Maintainer jurisdiction:** Bangladesh  
**Review cycle:** at least quarterly, and before a material release or change in product capability  
**Status:** compliance-awareness register; not a legal opinion, certification or finding of compliance

## 1. Purpose and limits

This register identifies selected AI, privacy, cybersecurity and software laws that may matter to Shikhi, its maintainer, distributors and people who use it to build or deploy AI systems. It distinguishes enacted requirements from proposals and policy guidance, and records future commencement dates where verified.

It is not an exhaustive survey of every country, sector, regulator, implementing rule or court decision. Laws can apply because of the location of a person, the people whose data are processed, where a product is made available, the type of service, or the intended use—not only because the maintainer is based in Bangladesh.

**No blanket compliance claim:** Shikhi has not been certified, audited or legally assessed as compliant with all laws worldwide. This document does not make that claim. A developer or deployer must obtain jurisdiction-specific advice for a real product, dataset, model or use case.

## 2. What Shikhi is today

The current repository describes Shikhi 0.3.0 as a local, bilingual English/Bangla domain-specific language and Python CLI for data preparation, existing-model LoRA fine-tuning, evaluation, inference and model-artifact workflows.

The current implementation:
- reads local datasets and writes local training/model artefacts;
- can download datasets and models from external services;
- can call a configured external AI provider through the `agent` command;
- delegates model training and inference to third-party Python libraries and local runtimes;
- does not itself provide a hosted, multi-tenant AI service or a foundation model;
- does not itself determine whether a user's downstream AI application is high-risk or lawful.

These facts are a snapshot of version 0.3.0, not a promise that future versions will have the same scope. If Shikhi becomes a hosted service, distributes its own trained foundation model, handles user accounts or personal data centrally, or adds automated decision-making functionality, this assessment must be revisited.

## 3. Role and applicability analysis

| Actor or activity | Potential legal role | What must be assessed |
|---|---|---|
| Shikhi interpreter distributed as software | Software supplier, manufacturer, distributor or developer, depending on jurisdiction and distribution model | Product scope, market placement, security obligations, consumer terms and vulnerability handling |
| Shikhi maintainer | Software publisher; potentially a data controller/fiduciary for any personal data the maintainer actually determines the purposes and means of processing | Repository operations, support channels, telemetry (if added), incident records and any data collected directly |
| User loading a dataset | Often the party deciding why and how the dataset is used; may be controller/data fiduciary or processor depending on facts | Lawful basis, notices, rights, retention, data minimisation, special-category/sensitive data and transfer rules |
| User selecting a model or dataset hosted elsewhere | User of a third-party model/dataset; possibly distributor if they republish it | Model/data licence, acceptable-use terms, provenance, restrictions and downstream notices |
| User fine-tuning or publishing a model | Potential developer/provider of a resulting AI system or model, depending on jurisdiction and actual role | Copyright, privacy, AI Act role, training-data transparency, model documentation, safety and intended use |
| User deploying an AI system | Deployer/operator/provider depending on the jurisdiction and system | Sector laws, high-impact use, transparency, human oversight, discrimination, security and monitoring |
| External AI provider | Independent provider or processor depending on contract and data flow | Provider terms, data-processing terms, retention, transfer mechanism and permitted input |

The labels “provider”, “deployer”, “manufacturer”, “developer”, “controller”, “processor”, “data-fiduciary” and “steward” are legal terms whose meaning varies by law. Do not assume one label applies globally.

## 4. Selected legal register

The following is a prioritised, non-exhaustive register based on official legislative or government sources reviewed on 18 December 2026.

### Bangladesh

#### Personal Data Protection Act 2026 (Act No. 63 of 2026)

**Status:** enacted; the Gazette states that most provisions are deemed effective from 6 November 2025.  
**Relevant scope:** the Act has territorial and extra-territorial reach described in section 1, including specified processing concerning people in Bangladesh.  
**Shikhi relevance:** high for the maintainer's jurisdiction and for users processing personal data connected with Bangladesh. Dataset loading or model training does not automatically make Shikhi's maintainer the data fiduciary; the role depends on who determines the purposes and means of processing.

Practical topics to assess include lawful processing, transparency, data-subject rights, sensitive data, security, retention, records and cross-border processing. Section 1(3) states that sections 23 and 31–35 have a separate commencement mechanism: the Government is to specify their effective date by Gazette notification after the stated 18-month period. Do not assume that those provisions are already operative without checking the latest notification.

Official references:
- [Bangladesh Government Press: April 2026 extraordinary Gazette index](https://www.dpp.gov.bd/bgpress/bangla/index.php/document/extraordinary_gazettes_monthly/2026-04-14)
- [Published Gazette text of Act No. 63 of 2026 (Bangla)](https://www.dpp.gov.bd/bgpress/bangla/index.php/home/download_file/gazettes/61156_38449.pdf)

The published Bangla text states that the Bangla version prevails in the event of a conflict with an English translation. Obtain Bangladesh legal advice for authoritative interpretation.

#### Cyber Security Act 2026 (Act No. 81 of 2026)

**Status:** enacted as Act No. 81 of 2026 on 10 April 2026 and amended by the Cyber Security (Amendment) Act 2026 (Act No. 99 of 2026) on 1 July 2026. The amendment omitted section 20 of the principal Act and took effect immediately. Check the latest Gazette for any later amendments and implementing instruments.
**Shikhi relevance:** the Act's definitions expressly refer to software makers, algorithm developers, AI virtual-agent developers, AI tools and computer data. This makes Bangladesh-specific review particularly important, but it does not mean every provision applies to every developer or that an ordinary Shikhi workflow is prohibited. The relevant section, actor, conduct and jurisdiction must be assessed.

Official references:
- [Bangladesh Laws: Cyber Security Act 2026](https://bdlaws.minlaw.gov.bd/act-print-1710/section-print-57943.html)
- [Bangladesh Laws: Cyber Security (Amendment) Act 2026, Act No. 99](https://bdlaws.minlaw.gov.bd/act-print-1728.html)
- [Bangladesh Government Press: April 2026 Gazette index](https://www.dpp.gov.bd/bgpress/bangla/index.php/document/extraordinary_gazettes_monthly/2026-04-14)
- [Bangladesh Government Press: July 2026 Gazette index](https://www.dpp.gov.bd/bgpress/index.php/document/get_extraordinary/62172)

### European Union / EEA

#### EU Artificial Intelligence Act — Regulation (EU) 2024/1689

**Status:** in force, with phased application. The European Commission's current timeline page says it takes account of amendments introduced by the Digital Omnibus on AI. Always check the current consolidated law and official timeline before relying on a date.

Key milestones shown on the Commission timeline:
- 2 February 2025: general provisions, AI-literacy provisions and prohibitions began applying.
- 2 August 2025: obligations for providers of general-purpose AI models began applying.
- 2 August 2026: most provisions, including Article 50 transparency requirements, began applying.
- 2 December 2026: the timeline lists additional prohibitions and a transition deadline for certain providers of synthetic-content-generating systems already placed on the market before 2 August 2026.
- 2 December 2027: Annex III high-risk AI system requirements are scheduled to apply.
- 2 August 2028: high-risk AI requirements for AI embedded in regulated products covered by Annex I are scheduled to apply.

**Shikhi relevance:** Shikhi currently orchestrates fine-tuning of existing models and is not, merely by doing so, automatically a provider of a general-purpose AI model. The legal role can change if the maintainer places a model or AI system on the EU market, substantially modifies one, or offers a covered service. Users who develop or deploy AI systems must assess their own provider/deployer roles and intended uses. Article 50 transparency rules may be relevant to systems or generated content, but do not automatically require a local workflow language to label every file it handles.

Official references:
- [European Commission AI Act implementation timeline](https://ai-act-service-desk.ec.europa.eu/en/ai-act/timeline/timeline-implementation-eu-ai-act)
- [Regulation (EU) 2024/1689 on EUR-Lex](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R1689)

#### Cyber Resilience Act — Regulation (EU) 2024/2847

**Status:** in force; main obligations apply from 11 December 2027. Article 14 reporting obligations apply from 11 September 2026.  
**Shikhi relevance:** potentially material if Shikhi is placed on the EU market as a product with digital elements and the relevant manufacturer obligations apply. The CRA also has a distinct regime for open-source software stewards; do not assume that a proprietary project qualifies for the open-source treatment. The actual scope, economic-operator role, product classification and any exclusions require legal assessment.

The Commission states that covered manufacturers must report actively exploited vulnerabilities and severe incidents. The reporting timetable includes an early warning within 24 hours and a notification within 72 hours. The Commission separately states that open-source software steward reporting obligations under Article 24(3) apply from 11 December 2027.

Official references:
- [Regulation (EU) 2024/2847 on EUR-Lex](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R2847)
- [European Commission: CRA reporting obligations](https://digital-strategy.ec.europa.eu/en/policies/cra-reporting)
- [European Commission: Cyber Resilience Act overview](https://digital-strategy.ec.europa.eu/en/policies/cyber-resilience-act)

#### GDPR — Regulation (EU) 2016/679

**Status:** applicable law.  
**Shikhi relevance:** potentially applies when personal data are processed in a territorial situation covered by the GDPR. Core principles include lawfulness, fairness, transparency, purpose limitation, data minimisation, accuracy, storage limitation, integrity and confidentiality. A user who selects and trains on personal data must assess their role, lawful basis, notices, rights, processor arrangements and international transfers.

Official reference:
- [GDPR consolidated text on EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng)

### United Kingdom

#### UK GDPR, Data Protection Act 2018 and Data (Use and Access) Act 2025

**Status:** UK GDPR and the Data Protection Act continue to apply, as amended. The UK Data (Use and Access) Act 2025 has been commenced in stages. The Government's commencement page, updated 12 October 2026, records that section 80 on automated decision-making came into force on 5 February 2026, and that the regulator's institutional transition to the Information Commission took effect on 30 September 2026.

**Shikhi relevance:** users deploying models to make decisions about people must assess the applicable rules for solely automated decisions, safeguards, transparency and data protection. Shikhi's built-in exact-match and token-F1 metrics are not a legal assessment or a substitute for human review.

Official references:
- [UK Government: DUAA commencement plans](https://www.gov.uk/guidance/data-use-and-access-act-2025-plans-for-commencement)
- [The Data (Use and Access) Act 2025](https://www.legislation.gov.uk/ukpga/2025/18/contents)

### United States

There is no single comprehensive federal AI statute that replaces state, federal privacy, consumer-protection, civil-rights, employment, health, financial and sector-specific laws. The following examples are particularly relevant.

#### California — AB 2013 (2024), Generative AI Training Data Transparency

**Status:** enacted as Chapter 817, Statutes of 2024.  
**Scope:** applies to covered developers of generative AI systems or services made available to Californians, subject to the statutory definitions, exclusions and dates. The law requires covered developers to publish a high-level summary of training data and specifies information to include. It is not a universal obligation on every user who fine-tunes a model locally.

**Shikhi relevance:** a user or business that develops and makes a covered generative AI system or service available to the public in California should assess whether it is a covered developer. Shikhi's role as a local tool supplier is a separate question.

Official reference:
- [California Legislature: AB 2013](https://leginfo.legislature.ca.gov/faces/billTextClient.xhtml?bill_id=202320240AB2013)

#### California — SB 53 (2025), Transparency in Frontier Artificial Intelligence Act

**Status:** signed into law on 29 September 2025.  
**Scope:** targeted requirements for qualifying large frontier AI developers, including transparency and safety-related mechanisms. Thresholds and definitions matter.

**Shikhi relevance:** the current Shikhi project is not shown to be a large frontier model developer. This law is tracked because future changes in Shikhi's business or model-development role could alter the assessment.

Official references:
- [Governor of California: SB 53 signed](https://www.gov.ca.gov/2025/09/29/governor-newsom-signs-sb-53-advancing-californias-world-leading-artificial-intelligence-industry/)
- [California Legislature: SB 53](https://leginfo.legislature.ca.gov/faces/billNavClient.xhtml?bill_id=202520260SB53)

#### Colorado — SB 26-189, Automated Decision-Making Technology

**Status:** enacted; scheduled to take effect on 1 January 2027.  
**Scope:** establishes obligations for developers and deployers of covered automated decision-making technology used in consequential decisions, with statutory definitions, exceptions and allocations of responsibility.

**Shikhi relevance:** users deploying models in covered consequential decisions should assess the law and its rules. The CLI itself is not automatically a developer or deployer of every downstream system built with it.

Official references:
- [Colorado General Assembly: SB 26-189](https://leg.colorado.gov/bills/sb26-189)
- [Colorado Attorney General: AI rulemaking and guidance](https://coag.gov/ai/)

### India

#### Digital Personal Data Protection Act 2023 and DPDP Rules 2025

**Status:** enacted rules with phased commencement. The Gazette was published on 13 November 2025. Rules 1, 2 and 17–21 commenced on publication. Rule 4 commenced on 13 November 2026. Rules 3, 5–16, 22 and 23 are scheduled to commence on 13 May 2027, eighteen months after publication, subject to any later amendment or commencement instrument.

**Shikhi relevance:** users processing personal data relating to people in India must check the Act, rules, commencement notifications, exemptions and cross-border provisions applicable to their activity. The May 2027 commencement milestone is upcoming at this review date.

Official reference:
- [Ministry of Electronics and Information Technology: DPDP Rules 2025 Gazette](https://www.meity.gov.in/static/uploads/2025/11/53450e6e5dc0bfa85ebd78686cadad39.pdf)

### South Korea

#### Framework Act on the Development of Artificial Intelligence and Establishment of a Foundation for Trust (AI Basic Act)

**Status:** effective 22 January 2026. The Korean Government announced a grace period of at least one year for implementation support. A grace period or administrative support announcement must not be treated as repeal or suspension of the Act.

**Shikhi relevance:** assess the Act and implementing decrees if the project or a downstream AI service is offered in or targets South Korea. Relevant themes include high-impact AI, generative AI, transparency, safety and provider/deployer responsibilities. The exact classification depends on the system and use.

Official references:
- [Korea.net: AI Basic Act takes effect](https://www.korea.net/NewsFocus/policies/view?articleId=286183&koreanId=286160)
- [Korea.net / Ministry of Science and ICT: implementation briefing](https://www.korea.net/Government/Briefing-Room/Press-Releases/view?articleId=8554&type=O)

### Japan

#### Act on Promotion of Research and Development and Utilization of AI-Related Technology

**Status:** in full effect from September 2025.  
**Character:** a national AI promotion and governance framework that assigns responsibilities and promotes appropriate AI research, development and use, including transparency, fairness and safety. It is not a direct equivalent of the EU AI Act's detailed risk-tier obligations.

**Shikhi relevance:** track Japanese government guidelines and assess any business activity targeting Japanese users or businesses. Do not represent the Act as imposing identical duties on every local developer.

Official reference:
- [Government of Japan: AI Act overview](https://www.gov-online.go.jp/hlj/en/november_2025/november_2025-08.html)

### China

#### Measures for Labelling AI-Generated Synthetic Content

**Status:** effective 1 September 2025.  
**Scope:** the measures apply to specified network information service providers within the scope of China's algorithm recommendation, deep synthesis and generative AI service rules. They address explicit and implicit labels for AI-generated synthetic content, platform responsibilities and user declarations.

**Shikhi relevance:** the current local CLI is not, merely by generating or fine-tuning locally, automatically a covered Chinese network information service provider. If Shikhi or a downstream service offers covered generation or distribution services in China, the rules require a specific assessment. Do not remove or falsify labels or provenance metadata.

Official references:
- [Cyberspace Administration of China: Labelling Measures (Chinese text)](https://www.cac.gov.cn/2025-03/14/c_1743654684782215.htm)
- [Cyberspace Administration of China: announcement](https://www.cac.gov.cn/2025-03/14/c_1743654685899683.htm)

### Australia

#### Proposed Australian AI Standards legislation

**Status as checked on 18 December 2026:** announced policy and planned legislation, not yet an enacted AI statute in the official material reviewed here. On 10 November 2026, the Australian Government announced that it intends to legislate mandatory AI safety and security protections through Australian AI Standards, focused on frontier AI companies wishing to operate in Australia. The Government said further details would follow as detailed work and consultation continued.

The announced policy areas include security controls throughout development and deployment, serious-risk management, independent evaluation, rapid incident notification, published safety/security frameworks and adaptation to updated standards. These should be described as announced future legislative intentions, not present statutory duties, until legislation is introduced, passed and commenced.

**Shikhi relevance:** the current project is not identified as a frontier AI developer. Monitor the proposed legislation and assess its final thresholds and definitions if Shikhi's model-development scale or business model changes. Existing Australian privacy, copyright, consumer, discrimination and sector-specific laws may apply independently.

Official reference:
- [Prime Minister of Australia: new AI safety and security protections, 10 November 2026](https://www.pm.gov.au/media/new-australian-ai-safety-and-security-protections)

### Singapore

#### Model AI Governance Framework for Agentic AI

**Status:** government guidance, not a standalone AI statute. Singapore's Ministry of Digital Development and Information announced the Model AI Governance Framework for Agentic AI on 22 January 2026. It recommends organisational and technical safeguards, risk management, human accountability and clear oversight.

**Shikhi relevance:** useful voluntary guidance if Shikhi later adds more autonomous agents or if users deploy agentic systems. Singapore's privacy, cybersecurity, consumer and sector-specific laws remain relevant where their scope is met. Do not present the framework itself as a binding statutory compliance certification.

Official references:
- [Singapore MDDI: Model AI Governance Framework for Agentic AI](https://www.mddi.gov.sg/newsroom/singapore-launches-new-model-ai-governance-framework-for-agentic-ai--/)
- [Singapore MDDI: parliamentary response on agentic AI governance, 5 August 2026](https://www.mddi.gov.sg/newsroom/mddi-s-response-to-pq-on-extending-model-ai-governance-framework-and-ai-verify-to-cover-agentic-ai-systems/)

### United Arab Emirates

#### Federal Decree-Law on the use of AI systems by federal entities (announced December 2026)

**Status:** the Emirates News Agency reported on 8 December 2026 that the UAE Government had issued a Federal Decree-Law regulating AI use by federal entities. The reported scope covers federal entities, their committees and entities or persons entrusted with government functions. The report expressly states that the law does not apply to private-sector establishments or establishments in free zones or financial free zones.

**Shikhi relevance:** not a general private-sector AI law on the description available. It may matter if Shikhi or a user is entrusted with government functions or supplies a covered federal-entity workflow. The exact decree number, official Arabic text, commencement and implementing Cabinet rules should be obtained and checked before making a legal determination.

Official reference:
- [Emirates News Agency: UAE Federal Decree-Law on AI use by federal entities, 8 December 2026](https://www.wam.ae/en/article/c3ncxte-uae-government-issues-federal-decree-law)

### Canada

#### Proposed Artificial Intelligence and Data Act (AIDA), Bill C-27

**Status:** Bill C-27 died on the order paper when Parliament was dissolved in March 2025; it did not become law. A Canadian Government briefing published in 2026 states that there was no AI-specific federal legislation before the House at the time of that briefing. It identifies existing privacy, copyright, criminal, human-rights and sector-specific laws as continuing to apply. This status should be rechecked for any bill introduced after the briefing date.

**Shikhi relevance:** monitor replacement federal legislation and provincial rules, including employment and privacy requirements.

Official references:
- [Government of Canada: Ministerial briefing on AI regulation](https://www.ised-isde.canada.ca/site/ised/en/parliamentary-committee-briefing-materials/minister-artificial-intelligence-and-digital-innovation-and-minister-responsible-federal-economic)
- [Office of the Privacy Commissioner of Canada: 2024–25 annual report](https://www.priv.gc.ca/media/6606/annual-report-2024-25.pdf)

### Brazil

#### AI Bill PL 2338/2023

**Status as checked on 18 December 2026:** not enacted. The Chamber approved an urgency request on 16 December 2026, and the bill was awaiting plenary deliberation. The Chamber's official tracking page recorded that the matter was not considered when the 16 December session ended; the Chamber reported on 17 December that a vote was expected on 21 December. This is a live legislative development, not an enacted obligation. Recheck the bill before relying on this status.

**Shikhi relevance:** monitor the bill and any substitute text closely. If enacted, the final text, commencement clause, implementing rules and Shikhi's role in the relevant activity will determine whether obligations apply.

Official references:
- [Brazilian Chamber of Deputies: PL 2338/2023 legislative status](https://www.camara.leg.br/proposicoesWeb/fichadetramitacao?idProposicao=2487262)
- [Chamber report, 17 December 2026: vote expected on 21 December](https://www.camara.leg.br/noticias/1331185-camara-pode-votar-na-segunda-feira-projeto-que-regulamenta-a-inteligencia-artificial)
- [Brazilian Federal Senate: PL 2338/2023 status](https://www25.senado.leg.br/web/atividade/materias/-/materia/157233)

## 5. Cross-border obligations that need separate review

The legal register above is not a substitute for assessing these areas:

- **Copyright and text/data mining:** rights in training inputs, database rights, exceptions, opt-outs, contractual restrictions, generated outputs and model weights differ across countries.
- **Privacy and sensitive data:** personal, health, biometric, financial, children's and employment data can trigger additional rules.
- **Sector regulation:** healthcare, finance, insurance, education, employment, housing, public services, critical infrastructure and law enforcement may have additional requirements.
- **Consumer and advertising law:** claims about model accuracy, capability, safety or autonomy must be substantiated.
- **Export controls and sanctions:** model weights, cryptography, chips, cloud access and destinations can be regulated.
- **Accessibility and equality:** AI interfaces and consequential decisions may engage accessibility, anti-discrimination and human-rights laws.
- **Records and incident reporting:** retention, breach notification, audit logs and regulator reporting periods vary by law and role.

## 6. Project-level compliance position

For version 0.3.0, the repository can accurately say that Shikhi is **compliance-aware by documentation**, not legally certified or universally compliant.

Current design facts that reduce some risks but do not eliminate them:
- the core workflow is local rather than a hosted multi-tenant service;
- syntax-only `--check` does not execute program handlers;
- provider integration is optional and the README warns that prompts/topics may be sent to an external provider;
- dataset/model download and training remain user-directed;
- the README distinguishes interpreter readiness from model quality.

Known documentation and governance gaps are tracked in:
- [DATA_GOVERNANCE.md](DATA_GOVERNANCE.md)
- [RESPONSIBLE_AI.md](RESPONSIBLE_AI.md)
- [SOFTWARE_SUPPLY_CHAIN.md](SOFTWARE_SUPPLY_CHAIN.md)
- [SECURITY.md](SECURITY.md)

## 7. Review and change control

The maintainer should:
1. Review this register at least every three months.
2. Recheck official legislation, commencement notices, regulator guidance and court decisions before a release that materially changes functionality or distribution.
3. Record the exact law, amendment, date checked, official source and effect on Shikhi.
4. Mark proposed bills as proposals, not law.
5. Update role and scope analysis if Shikhi adds hosting, accounts, telemetry, model distribution, automated decisions, content generation or commercial services.
6. Obtain qualified legal advice before making jurisdiction-specific compliance claims or entering a regulated market.

**Next scheduled review:** 18 March 2027.

## 8. Legal notice

This document is general technical and regulatory information, not legal advice. It does not create a lawyer-client relationship, certify compliance, guarantee that a dataset or model may lawfully be used, or allocate legal responsibility between Shikhi and its users. Laws and official guidance may change after the review date. The official legislation and regulator materials take precedence over this summary.
