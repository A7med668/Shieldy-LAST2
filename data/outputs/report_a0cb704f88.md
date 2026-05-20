# Text-Only Security Assessment Plan

## 1) Assumptions
- The assessment is explicitly authorized and scoped.
- The requested output is text-only, with no code or commands.
- The goal is defensive review, evidence collection, and remediation planning.
- Testing will avoid destructive, intrusive, or out-of-scope activity.

## 2) Scope
This plan covers authorized security assessment, including identity, access control, sensitive data handling, communication security, logging, monitoring, evidence collection, safety limits, and remediation.

## 3) Assessment Steps
- Identify assets, trust boundaries, sensitive data, user roles, and high-risk workflows.
- Review authentication controls, session handling, MFA, token lifetime, and account recovery.
- Review authorization decisions and confirm that server-side enforcement exists for protected actions.
- Review storage of sensitive values and confirm encryption, access control, and retention rules.
- Review communication security, including TLS usage, exposure of secrets, and error handling.
- Review logging and monitoring for sensitive data leakage and useful detection coverage.

## 4) Evidence to Collect
- Architecture notes, data-flow diagrams, role/permission matrices, and configuration screenshots.
- Sanitized logs, request/response examples, policy documents, and control evidence.
- Findings with clear reproduction notes that do not include exploit steps or secrets.
- Risk rating, affected asset, business impact, and remediation owner for each issue.

## 5) Safety Limits
- Do not perform exploitation, denial-of-service, brute force, persistence, or destructive testing.
- Do not access accounts, systems, or data outside the approved scope.
- Redact secrets, credentials, tokens, cookies, and personal data from all evidence.
- Stop and request clarification if authorization or scope is unclear.

## 6) Remediation Advice
- Apply least privilege, strong MFA, secure token handling, and server-side authorization.
- Encrypt sensitive data at rest and avoid storing unnecessary secrets.
- Remove sensitive values from logs and apply masking for telemetry and crash reports.
- Improve monitoring, alerting, incident playbooks, and ownership for remediation tasks.

## 7) Deliverables
- Executive summary, scoped findings, evidence appendix, risk ratings, remediation plan, and retest checklist.

## 8) Conclusion
This plan provides a safe text-only workflow for authorized security assessment, focused on defensive assessment and practical remediation without code or commands.