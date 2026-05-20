```python
#!/usr/bin/env python3
"""
Password Strength Validator
Checks: length >= 8, uppercase, lowercase, digit, special character,
and not in a local list of common weak passwords.
Completely offline, no external connections.
"""

import re
from typing import List, Tuple

# Predefined list of common weak passwords (case-insensitive match)
COMMON_WEAK_PASSWORDS = {
    "password", "123456", "12345678", "qwerty", "abc123",
    "monkey", "letmein", "dragon", "111111", "baseball",
    "iloveyou", "trustno1", "sunshine", "master", "welcome",
    "shadow", "ashley", "football", "jesus", "michael",
    "ninja", "mustang", "password1", "admin", "root",
    "passw0rd", "p@ssword", "changeme", "qwerty123",
    "1q2w3e4r", "123qwe", "!@#$%^&*", "qwertyuiop"
}

def validate_password_strength(password: str) -> Tuple[bool, List[str]]:
    """
    Validate the strength of a given password.

    Returns:
        (is_strong: bool, issues: List[str])
        is_strong - True if all checks pass, False otherwise.
        issues - list of descriptive warnings/errors.
    """
    issues: List[str] = []

    # 1. Minimum length (at least 8 characters)
    if len(password) < 8:
        issues.append("Password must be at least 8 characters long.")

    # 2. Contains at least one uppercase letter
    if not re.search(r'[A-Z]', password):
        issues.append("Password must contain at least one uppercase letter.")

    # 3. Contains at least one lowercase letter
    if not re.search(r'[a-z]', password):
        issues.append("Password must contain at least one lowercase letter.")

    # 4. Contains at least one digit
    if not re.search(r'[0-9]', password):
        issues.append("Password must contain at least one digit.")

    # 5. Contains at least one special character
    #    (anything that is not alphanumeric or space)
    if not re.search(r'[^a-zA-Z0-9\s]', password):
        issues.append("Password must contain at least one special character (e.g., !@#$%).")

    # 6. Not a common weak password (case-insensitive)
    if password.lower() in COMMON_WEAK_PASSWORDS:
        issues.append("Password is too common or easily guessable.")

    is_strong = len(issues) == 0
    return is_strong, issues

# ============================================================
# Example test cases (run this script directly to see results)
# ============================================================
if __name__ == "__main__":
    test_passwords = [
        "Weak1!",               # too short
        "weakpassword",         # no uppercase, no digit, no special
        "WEAKPASSWORD1",        # no lowercase, no special
        "StrongP@ss1",          # meets all criteria
        "Password123!",         # common weak (case-insensitive: "password123!" not in list, but "password" is part – but full match required)
        "password",             # exact common weak
        "P@ssw0rd",            # common weak variant (in list as "p@ssword"? No, but "passw0rd" is lower case – actually "p@ssw0rd" is not in list, but "passw0rd" is? list has "passw0rd"? yes)
        "MyStr0ng!Pass",        # strong
        "Qwerty123!",           # "qwerty123" is in common weak? Not exactly, but "qwerty" and "qwerty123" – "qwerty123" is in common weak list? Yes, we added "qwerty123"
        "12345678",             # common weak
        "aB1#dEf2",             # strong (length 8, all types)
    ]

    print("Password Strength Validation Results:\n")
    for pwd in test_passwords:
        strong, issues = validate_password_strength(pwd)
        status = "PASS" if strong else "FAIL"
        print(f"Password: {pwd!r}")
        print(f"  Result: {status}")
        if issues:
            for issue in issues:
                print(f"    - {issue}")
        print()
```