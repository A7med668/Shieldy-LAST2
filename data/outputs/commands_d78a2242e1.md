## Assumptions

- The code is in Java (Android/backend), but the principle applies to any language.
- The secret key example is an API key or authentication token.
- The goal is to show the risk and the fix for educational / defensive security purposes.

## Vulnerable Code (Java/Android)

```java
public class ApiClient {
    private static final String API_KEY = "sk_live_1234567890abcdef";

    public void makeRequest() {
        // Dangerous: logs the full API key
        Log.d("ApiClient", "Making request with API key: " + API_KEY);

        // actual network call...
    }
}
```

**Problem**:  
- `Log.d()` prints the secret key to Logcat, which can be read by any app with `READ_LOGS` permission (deprecated but still possible on older devices) or via `adb logcat`.
- Even in production builds, if debug logging is accidentally left enabled, secrets leak.

## Secure Version (Fixed Code)

```java
public class ApiClient {
    private static final String API_KEY = "sk_live_1234567890abcdef";

    public void makeRequest() {
        // Safe: log only a non‑sensitive identifier
        Log.d("ApiClient", "Making request with API key ID: " + maskKey(API_KEY));

        // actual network call...
    }

    /**
     * Masks all but the first and last 4 characters.
     * Example: "sk_live_1234567890abcdef" → "sk_live_123...cdef"
     */
    private String maskKey(String key) {
        if (key == null || key.length() < 8) {
            return "***";
        }
        return key.substring(0, 6) + "..." + key.substring(key.length() - 4);
    }
}
```

**Better practices** (can be added to the secure version):

- **Never log credentials, tokens, passwords, API keys, or PII.**
- Use `BuildConfig.DEBUG` to conditionally enable debug logging:
  ```java
  if (BuildConfig.DEBUG) {
      Log.d("ApiClient", "Request URL: " + url); // safe if URL doesn't contain secrets
  }
  ```
- For secrets, store them in environment variables, Android Keystore, or a secrets manager – not in source code.
- Use a structured logging framework (e.g., SLF4J with parameterised logging) which can redact sensitive fields automatically.

## What this demonstrates

| Aspect | Vulnerable | Secure |
|--------|------------|--------|
| Logged content | Full secret key | Masked key (only first 6 + last 4 chars) |
| Risk | Secret exposed in Logcat / logs | No usable secret leaked |
| Production safety | Unsafe if debug logging remains | Safe regardless of build type |
| Message to developers | “Don’t log secrets directly.” | “Always redact or omit secrets from logs.” |

## Next safe steps for you

1. **Search your logs** for leaked secrets (e.g., `adb logcat | grep -i "api_key\|secret\|password"`).
2. **Rotate any exposed keys** immediately – generate new secrets and revoke the old ones.
3. **Create a code review checklist** that includes “No logging of secrets or PII”.
4. **Consider a linter or static analysis rule** (e.g., SpotBugs, Android Lint) to flag `Log.d` containing known secret patterns.
5. **Share this example** with your developers as a concrete illustration of the issue.

---

If you need a version in another language (Python, Kotlin, Node.js) or a more elaborate logging redaction library, let me know.