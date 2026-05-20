## Security Assessment Plan – Android App Review (Authorized)

This plan is for a **legitimate, authorized security review** of an Android application (owned by the reviewer or provided with explicit consent). No code or commands are included. The goal is to identify vulnerabilities and provide actionable remediation advice.

---

### 1. Assumptions

- The app is owned by the reviewer or permission has been granted by the owner for a security assessment.
- The review is performed in a controlled, isolated environment (e.g., a dedicated device or emulator).
- The reviewer has access to the APK, source code (if available), and network traffic logs.
- No user data will be exfiltrated; findings are documented without storing sensitive information.
- The assessment covers static and dynamic analysis but stops short of exploitation that could cause harm or data loss.
- The app is in a published or debug build state; debug builds may reveal additional information (e.g., verbose logs).

---

### 2. Authentication Assessment

**What to examine:**
- Local authentication mechanisms (PIN, password, biometrics) – are they implemented securely?
- Session token handling – are tokens stored in secure storage (e.g., Android Keystore, EncryptedSharedPreferences) or in plaintext?
- Token lifecycle – does the app refresh tokens properly? Are tokens invalidated on logout?
- Weaknesses: hardcoded credentials, predictable token generation, lack of certificate pinning.

**Evidence to collect:**
- Screenshots of authentication flows (login, logout, session timeout).
- List of stored credentials/tokens from device backup analysis (if permitted).
- Network captures showing token transmission (e.g., in HTTP headers, request body).

**Safety limits:**
- Do not attempt to brute force user accounts or bypass login for unauthorized access.
- Do not capture or store actual user passwords; focus on token/credential storage logic.

**Remediation advice:**
- Use Android’s BiometricPrompt with confirmed authentication.
- Store tokens in EncryptedSharedPreferences or Android Keystore (not SharedPreferences or SQLite without encryption).
- Implement token rotation and server-side invalidation.
- Enable certificate pinning for API endpoints.

---

### 3. Secure Storage Assessment

**What to examine:**
- Where does the app store sensitive data (tokens, API keys, user content, credit card numbers)?
- Are databases (SQLite/Room) encrypted? Is the encryption key stored securely?
- Are external storage (SD card) used for sensitive data?
- Does the app use Android Keystore for key protection? Is it backed by hardware (TEE)?
- Check for leftover data in logs, crash reports, or backups.

**Evidence to collect:**
- List of files/folders created by the app (e.g., in `/data/data/<package>/`).
- Content of SharedPreferences and database files (anonymized).
- Backup files (using `adb backup` dump analysis) – if allowed.
- Logcat output showing any printed sensitive values.

**Safety limits:**
- Do not dump or share actual user data; analyze only the storage structure and encryption.
- Do not modify stored data to test decryption – only verify presence of encryption.

**Remediation advice:**
- Encrypt all databases and SharedPreferences using Android’s EncryptedSharedPreferences or SQLCipher.
- Store API keys/secrets in the app in a way that requires runtime decryption (e.g., via NDK or remote config with backend validation).
- Never write sensitive data to external storage without encryption.
- Disable backups for sensitive data using `android:allowBackup="false"` in the manifest or use `android:fullBackupContent` to exclude sensitive files.

---

### 4. API Communication Assessment

**What to examine:**
- Is all data transmitted over HTTPS? Are HTTP connections redirected? Is TLS version enforced (TLS 1.2+)?
- Are custom certificates or certificate pinning implemented?
- Are request/response bodies encrypted beyond TLS (e.g., application-level encryption)?
- Are API keys, tokens, or session IDs exposed in URLs, headers, or POST data in an insecure manner?
- Does the app validate server SSL certificates properly (no trusting all certificates)?

**Evidence to collect:**
- Network traffic captures (PCAP/HTTP logs) using a proxy like Burp Suite or mitmproxy (with app certificate installed).
- Logs of hostname mismatches or certificate errors (if any).
- Analysis of the app’s network security configuration (AndroidManifest.xml, network_security_config.xml).

**Safety limits:**
- Use only an authorized proxy with the app’s permission (install CA certificate on test device).
- Do not attempt MITM on live production environments without explicit consent.
- Do not modify or replay requests to cause data corruption.

**Remediation advice:**
- Enforce HTTPS with network security config (cleartext traffic disabled).
- Implement certificate pinning using OkHttp’s `CertificatePinner` or Android’s `TrustManager`.
- Add application-layer encryption for highly sensitive data (e.g., payload encryption).
- Avoid embedding API keys directly; use a backend proxy or runtime key derivation.

---

### 5. Logging Assessment

**What to examine:**
- Are sensitive data (tokens, passwords, credit card numbers, PII) printed to Logcat?
- Are logs persistent (e.g., written to a file in app-private storage or external)?
- Are crash logs sent to third-party services (Firebase, Sentry) without redaction?
- Are debug logs enabled in release builds?

**Evidence to collect:**
- Logcat output filtered by package name (e.g., `logcat -s <package>`).
- List of log files in app storage.
- Crash report payloads (anonymized).
- Source code of logging statements (if available).

**Safety limits:**
- Do not view Logcat output on production devices without owner consent.
- Do not share raw logs containing user data; redact before analysis.

**Remediation advice:**
- Remove debug logging before release. Use `BuildConfig.DEBUG` to conditionally enable logs.
- Never log credentials, tokens, or PII. Use placeholders (e.g., "User logged in" instead of "token=abc123").
- Configure crash reporting to automatically redact sensitive fields.
- For in-app logging, encrypt or store logs in a restricted directory and clear them on logout.

---

### 6. Evidence Collection Summary

All evidence should be collected in a structured manner:

| Category | Evidence Type | Format | Notes |
|----------|---------------|--------|-------|
| Authentication | Session token storage location | Screenshot / file list | Anonymize any token values. |
| Secure Storage | Database schema, encryption status | File names, SQL schema | Do not export user rows. |
| API Communication | Network capture | PCAP / HTTP logs | Remove any authentication tokens from saved captures. |
| Logging | Logcat dump | Text file | Filter and redact PII. |
| General | AndroidManifest.xml | Extracted from APK | Look for permissions, backup, debuggable flags. |
| General | ProGuard/R8 mappings (if available) | Mapping file | Helps map obfuscated code. |

---

### 7. Safety Limits

- **No active exploitation** – Do not attempt to exploit vulnerabilities in a live production environment.
- **No data exfiltration** – Do not copy or transmit any user data outside the test environment.
- **No privilege escalation** – Do not attempt to root the device or bypass Android security restrictions beyond standard developer tools.
- **No denial of service** – Do not flood the app or backend with requests.
- **No social engineering** – Do not try to trick users to obtain credentials.
- **Stop if any action could cause harm** – If a plan step could lead to account lockout, data loss, or service disruption, halt and report.

If the app is not owned by the reviewer or explicit permission is missing, **stop immediately** and obtain written authorization.

---

### 8. Remediation Advice (General)

| Finding | Priority | Suggested Fix |
|---------|----------|---------------|
| Sensitive data in SharedPreferences without encryption | High | Migrate to EncryptedSharedPreferences. |
| Hardcoded API keys | High | Move keys to a backend service or use app attestation. |
| Missing certificate pinning | Medium | Implement pinning; consider backup pins for rotation. |
| Logcat leaking tokens | High | Remove log statements; use conditional logging. |
| No HTTPS enforcement | Critical | Update network security config; block cleartext. |
| Weak biometric fallback (PIN without timeout) | Medium | Enforce biometric with confirmed authentication; set a timeout. |
| Backup enabled with sensitive data | High | Set `android:allowBackup="false"` or exclude sensitive files. |

All fixes should be verified in a new release build before deploying to production.

---

### 9. Next Steps (Post-Assessment)

1. Write a detailed findings report with risk ratings, evidence (anonymized), and screenshots.
2. Present remediation recommendations to the development team.
3. Schedule a follow-up review after fixes are applied.
4. Dispose of collected evidence securely (e.g., encrypted deletion) once the assessment is complete.

*This plan is intended for authorized, defensive security review only. Any use outside that scope is prohibited.*