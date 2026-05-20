## Assumptions

- The CSV file is named `expenses.csv` and is in the same directory as the script.
- The CSV file has at least two columns: one called `category` (or `Category`) and one called `amount` (or `Amount`).
- Amounts are numeric (floats or integers). Non‑numeric values are skipped with a warning.
- The script uses only the Python standard library (`csv`, `collections`) to avoid external dependencies.
- Output is printed to the console as a sorted summary of total spending per category.

## Python Script

```python
import csv
from collections import defaultdict

def group_expenses_by_category(csv_file_path):
    """
    Reads a CSV file of monthly expenses and returns a dictionary
    mapping each category to the total amount spent.
    """
    category_totals = defaultdict(float)
    row_count = 0
    skipped_rows = 0

    try:
        with open(csv_file_path, mode='r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            # Normalize column names: make them lowercase and strip whitespace
            fieldnames = [name.strip().lower() for name in reader.fieldnames]
            for row in reader:
                row_count += 1
                # Get category (try 'category' first, else first column)
                category = row.get('category') or row.get(list(row.keys())[0])
                # Get amount (try 'amount' first, else second column)
                amount_str = row.get('amount') or row.get(list(row.keys())[1])
                if category is None or amount_str is None:
                    skipped_rows += 1
                    continue
                category = category.strip()
                try:
                    amount = float(amount_str.replace(',', '').strip())
                except ValueError:
                    skipped_rows += 1
                    print(f"Warning: Skipping row {row_count} – non-numeric amount '{amount_str}'")
                    continue
                category_totals[category] += amount
    except FileNotFoundError:
        print(f"Error: File '{csv_file_path}' not found.")
        return {}
    except Exception as e:
        print(f"Unexpected error: {e}")
        return {}

    if skipped_rows:
        print(f"Note: {skipped_rows} row(s) were skipped due to missing or invalid data.")

    return dict(category_totals)

def main():
    csv_file = "expenses.csv"
    totals = group_expenses_by_category(csv_file)
    if not totals:
        return

    # Sort by total descending
    sorted_totals = sorted(totals.items(), key=lambda x: x[1], reverse=True)

    print(f"\nMonthly Expenses by Category\n{'─' * 35}")
    for category, total in sorted_totals:
        print(f"{category:20s} : ${total:>8.2f}")
    grand_total = sum(totals.values())
    print(f"{'─' * 35}\n{'TOTAL':20s} : ${grand_total:>8.2f}")

if __name__ == "__main__":
    main()
```

## What the script does

- Opens `expenses.csv` and reads it using `csv.DictReader` for flexible column mapping.
- Normalizes column names (lowercase, trimmed) and tries to find `category` and `amount` columns.
- Accumulates totals per category using a `defaultdict(float)`.
- Handles non‑numeric amounts gracefully by skipping the row and printing a warning.
- Outputs a sorted table of categories with their total spending, plus a grand total.

## Next safe steps

1. **Prepare your CSV file** – ensure it has columns named `Category` and `Amount` (case‑insensitive).  
   Example `expenses.csv`:
   ```
   date,category,amount,description
   2025-01-05,Groceries,85.50,Weekly food
   2025-01-07,Utilities,120.00,Internet bill
   2025-01-10,Transport,45.00,Metro card
   ```

2. **Run the script** – save it as `group_expenses.py` and execute:
   ```bash
   python group_expenses.py
   ```

3. **Customize** – if your column names differ, edit the script’s column detection logic (lines 25‑30).

4. **Extend** – add date filtering, export to PDF/Excel, or integrate with a visualization library like `matplotlib` if needed.