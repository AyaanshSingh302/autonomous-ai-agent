# Digital Personal Data Protection (DPDP) Act 2023 — Operational Compliance Reference

## Section 8(5) — Reasonable Security Safeguards
A Data Fiduciary shall protect personal data in its possession or under its control, including in respect of any processing undertaken by it or on its behalf by a Data Processor, by taking reasonable security safeguards to prevent personal data breach.

Operational verification checks:
- Enforce encryption at rest (AES-256) and in transit (TLS 1.2/1.3) for all personal data stores.
- Restrict administrative SSH/RDP and database ports from public internet (`0.0.0.0/0` must never be permitted).
- Enforce MFA and least-privilege RBAC for administrative consoles and VPN access.

## Section 8(6) — Personal Data Breach Notification
In the event of a personal data breach, the Data Fiduciary shall give the Data Protection Board of India and each affected Data Principal intimation of such breach in the prescribed form and manner.

SOC Triage Requirement:
- Any confirmed unauthorized access to customer PII databases, credential stuffing success, or suspicious outbound exfiltration must be escalated as **HIGH** or **CRITICAL** severity and logged with exact timestamps, source IPs, and affected assets.

## Section 8(7) — Data Retention and Erasure
Personal data must be erased upon withdrawal of consent or as soon as it is reasonable to assume that the specified purpose is no longer being served, unless retention is necessary for compliance with law.
