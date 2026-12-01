# Zero Trust Networking (pfSense / FortiGate) & 24x7 SOC Triage SOP

## Firewall & Zero Trust Hardening Baseline
1. **No WAN Management Exposure**: Disable SSH (TCP/22), WebGUI (TCP/443), and SNMP from `WAN` / `0.0.0.0/0` on pfSense and FortiGate appliances. Restrict management to Management VLAN or WireGuard/IPsec VPN with MFA.
2. **Default-Deny Egress & Micro-Segmentation**: Restrict outbound traffic from internal database and application subnets to explicitly allowlisted destinations and ports.
3. **Brute-Force Mitigation**: Enable rate-limiting, fail2ban/IP lockout, and geo-IP restrictions on VPN/SSH gateways.

## 24x7 SOC Incident Triage Playbook
1. **Perceive & Collect**: Inspect firewall (`filterlog`), authentication (`sshd`, VPN), and application logs; extract source/destination IPs, ports, usernames, and event counts.
2. **Correlate**: Distinguish blocked reconnaissance scans from successful authentications or outbound C2/exfiltration connections.
3. **Map Compliance Impact**: Cross-reference findings against ISO 27001 Annex A (A.8.15, A.8.16, A.8.20) and DPDP Act 2023 Section 8(5)/8(6) if PII systems are involved.
4. **Remediate & Verify**: Propose concrete firewall rule changes, block offending IPs, rotate compromised credentials, and re-verify configuration baselines.
