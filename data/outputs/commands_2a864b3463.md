## Assumptions

- You have read access to your local Android project directory.
- The project uses Java or Kotlin source files (`.java`, `.kt`) and XML resource files.
- The script is read-only (no modifications).
- You will run the script from a terminal where Python 3 is available.

## Commands / Code

```python
#!/usr/bin/env python3
"""
Android Security Scan – Hardcoded Secrets, Insecure SharedPreferences, Sensitive Logging
Usage: python3 android_security_scan.py <project_root>
"""

import os
import re
import sys

def scan_file(filepath):
    """Scan a single file for patterns and return list of findings."""
    findings = []
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
    except Exception as e:
        return [(f"Error reading {filepath}: {e}", "ERROR")]

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        # Skip comments and empty lines
        if stripped.startswith('//') or stripped.startswith('*') or stripped.startswith('#'):
            continue
        if not stripped:
            continue

        # 1. Hardcoded secrets – look for assignment to string literals that look like secrets
        secret_patterns = [
            r'(?i)(api[_-]?key|secret|password|token|auth[_-]?token|access[_-]?key|private[_-]?key)\s*=\s*["\'][^"\']+["\']',
            r'(?i)(?<!\.)password\s*=\s*["\'][^"\']+["\']',
        ]
        for pat in secret_patterns:
            if re.search(pat, stripped):
                findings.append((filepath, lineno, stripped[:120], "HARDCODED_SECRET"))

        # 2. Insecure SharedPreferences – MODE_PRIVATE is default but explicit MODE_WORLD_READABLE/WRITEABLE is bad
        if re.search(r'(?i)MODE_WORLD_READABLE|MODE_WORLD_WRITEABLE', stripped):
            findings.append((filepath, lineno, stripped[:120], "INSECURE_SHAREDPREFERENCES"))

        # 3. Sensitive logging – Log.d, Log.i or System.out/err with potential sensitive data
        if re.search(r'(?i)Log\.(d|i|v)\s*\(.*["\'](password|token|secret|key|auth)', stripped):
            findings.append((filepath, lineno, stripped[:120], "SENSITIVE_LOGGING"))
        if re.search(r'(?i)System\.(out|err)\.print(ln)?\s*\(.*["\'](password|token|secret|key|auth)', stripped):
            findings.append((filepath, lineno, stripped[:120], "SENSITIVE_LOGGING"))

    return findings

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 android_security_scan.py <project_root>")
        sys.exit(1)

    root = sys.argv[1]
    if not os.path.isdir(root):
        print(f"Error: {root} is not a directory.")
        sys.exit(1)

    print(f"Scanning Android project: {root}\n")

    # Collect relevant source file extensions
    source_extensions = {'.java', '.kt', '.xml'}
    all_findings = []

    for dirpath, dirnames, filenames in os.walk(root):
        # Skip build directories and .gradle
        if '/build/' in dirpath or '/.gradle/' in dirpath:
            continue
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in source_extensions:
                full_path = os.path.join(dirpath, fname)
                all_findings.extend(scan_file(full_path))

    if not all_findings:
        print("No issues found.")
        return

    # Group by category
    categories = {"HARDCODED_SECRET": "Hardcoded Secrets", "INSECURE_SHAREDPREFERENCES": "Insecure SharedPreferences", "SENSITIVE_LOGGING": "Sensitive Logging"}
    for cat_code, cat_name in categories.items():
        cat_findings = [f for f in all←←← all_findings if f‘0].]

    for cat_finding in cat_findinːs:
        print(cat_finding.pack() + secondHanding (呀 Porkets20