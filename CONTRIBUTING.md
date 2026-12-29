# Contributing Guide

Thank you for contributing to **Anomaly Detection in Financial Transactions Using Machine Learning**.

## Development Setup
1. Clone this repository.
2. Create a virtual environment (`python -m venv .venv`) and activate it.
3. Install dependencies: `pip install -r requirements.txt`.
4. Download `creditcard.csv` from Kaggle into `data/raw/creditcard.csv` (not tracked in Git because it exceeds GitHub's 100 MB limit).

## Quality Checks Before Opening a Pull Request
- Keep all file paths and column constants centralized in `src/config.py`.
- Never include `Class` as an input feature or fit preprocessors on validation/test sets.
- Always use parameterized (`?`) SQL queries in `src/database.py`.
- Run `pytest -v` and confirm all tests pass.
- Do not commit `.venv/`, `data/raw/*.csv`, `models/*.joblib`, `.db` files, or secrets.
