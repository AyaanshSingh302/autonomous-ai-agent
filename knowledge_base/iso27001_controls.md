# ISO/IEC 27001:2022 Annex A — Core Technical Controls Reference

## A.8.15 — Logging
Logs that record activities, exceptions, faults, and other relevant events shall be produced, stored, protected, and analyzed.
- Centralize firewall, authentication, and application logs with synchronized NTP timestamps.
- Retain audit logs securely and prevent unauthorized tampering or deletion.

## A.8.16 — Monitoring Activities
Networks, systems, and applications shall be monitored for anomalous behavior and appropriate actions taken to evaluate potential information security incidents.
- Trigger automated SOC alerts on repeated failed SSH/VPN logins (brute force), impossible travel, or unusual outbound data transfers.

## A.8.20 & A.8.22 — Network Security & Segregation of Networks
Networks and network devices shall be secured, managed, and controlled to protect information in systems and applications. Groups of information services, users, and information systems shall be segregated.
- Isolate management interfaces (pfSense WebGUI, FortiGate HTTPS/SSH admin, database ports) to dedicated Management VLANs or Zero Trust VPN jump hosts.

## A.8.8 — Management of Technical Vulnerabilities
Information about technical vulnerabilities of information systems in use shall be obtained, exposure evaluated, and appropriate measures taken.
- Prioritize patching internet-facing services and eliminating overly permissive firewall rules (`ANY -> ANY` or `0.0.0.0/0` admin access).
