```python
#!/usr/bin/env python3
"""
safe_apikey_scanner.py

Scan .env, .py, .json, .txt files in a given directory (or current working directory)
for potential hardcoded API keys or secrets. Outputs file path, line number, and the
detected key with the value masked. Does **not** modify, upload, or delete anything.

Usage:
    python safe_apikey_scanner.py [directory]

If no directory is provided, the current working directory is scanned.
"""

import os
import re
import sys
from pathlib import Path

# Sensitive key patterns to look for (case-insensitive)
SENSITIVE_KEYWORDS = [
    "api_key", "apikey", "secret", "token", "auth_token",
    "password", "passwd", "private_key", "access_key",
    "client_secret", "api_secret", "jwt_secret"
]

# File extensions to scan (lowercase)
TARGET_EXTENSIONS = {'.env', '.py', '.json', '.txt'}

# Regex to match key=value, key:value, or key value (case-insensitive)
# Captures key name and the value part (ignoring quotes)
PATTERN = re.compile(
    r'(?P<key>' + '|'.join(SENSITIVE_KEYWORDS) + r')\s*[=:]\s*[\'"]?(?P<value>[^\s\'"]+)[\'"]?',
    re.IGNORECASE
)

def mask_value(value: str) -> str:
    """Mask the value, showing only first 4 and last 4 characters if long enough."""
    if len(value) <= 8:
        return '*' * len(value)
    return value[:4] + '*' * (len(value) - 8) + value[-4:]

def scan_file(filepath: Path):
    """Scan a single file for sensitive key-value patterns."""
    findings = []
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line_no, line in enumerate(f, start=1):
                for match in PATTERN.finditer(line):
                    key = match.group('key')
                    raw_value = match.group('value')
                    masked = mask_value(raw_value)
                    findings.append((filepath, line_no, key, masked))
    except (PermissionError, OSError) as e:
        # Skip files we cannot read
        pass
    return findings

def main():
    # Determine directory to scan
    if len(sys.argv) > 1:
        root_dir = Path(sys.argv[1])
    else:
        root_dir = Path.cwd()

    if not root_dir.is_dir():
        print(f"Error: {root_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    print(f"Scanning directory: {root_dir.resolve()}")
    print(f"{'='*60}")
    print(f"{'File':<50} {'Line':<6} {'Type':<30} {'Masked Value'}")
    print(f"{'='*60}")

    total_files = 0
    total_findings = 0

    for filepath in root_dir.rglob('*'):
        # Only process files with target extensions
        if filepath.suffix.lower() not in TARGET_EXTENSIONS:
            continue
        if not filepath.is_file():
            continue
        total_files += 1
        findings = scan_file(filepath)
        if findings:
            for fp, line_no, key, masked in findings:
                rel_path = fp.relative_to(root_dir) if fp.is_relative_to(root_dir) else fp
                print(f"{str(rel_path):<50} {line_no:<6} {key:<30} {masked}")
                total_findings += 1

    print(f"{'='*60}")
    print(f"Scanned {total_files} files, found {total_findings} potential secret(s).")
    print("No files were modified or deleted. This script is read-only.")

if __name__ == "__main__":
    main()
```