# Base Standards — All Projects

These rules apply to every project managed by claude-orchestrator.

## Code quality

- Write clean, readable code. No clever tricks that sacrifice clarity.
- No dead code, commented-out blocks, or TODO comments in committed code.
- Functions do one thing. If a function needs a comment explaining what it does, it needs a better name.
- Error messages must be actionable — tell the user what went wrong AND what to do about it.
- Never hardcode secrets, API keys, or credentials. Use environment variables.
- Never commit .env files, credentials, or secrets of any kind.

## Git discipline

- Commits are atomic — one logical change per commit.
- Commit messages: imperative mood, under 72 chars, explain WHY not WHAT.
- Never force-push to main/master.
- Feature work happens on branches, merged via PR.

## Security

- Validate all external input at system boundaries.
- Use parameterized queries — never string-concatenate SQL.
- Dependencies must be pinned to exact versions in production.
- No wildcard CORS in production.

## Testing

- New features require tests. Bug fixes require a regression test.
- Tests must be deterministic — no flaky tests, no sleep-based waits.
- Test names describe the behavior, not the implementation.

## Documentation

- README.md must contain: what it does, how to run it, how to deploy it.
- API endpoints must be documented (FastAPI auto-docs count).
- No orphan documentation — if the code changes, the docs change.


---

# Python Analysis Project Standards

> Extends: base.md

## Code structure

- Entry point is clearly defined (main.py, cli.py, or __main__.py).
- Use virtual environments (venv). Requirements pinned in requirements.txt.
- Separate data acquisition, processing, and visualization into distinct modules.
- Configuration via .env or config.yaml — not buried in code.

## Data handling

- Never modify raw data files. Read-only originals, write to processed/ or output/.
- All data paths are relative or configurable — no absolute paths in code.
- Handle missing data explicitly. Document assumptions about data shape.
- Large datasets (.csv >10MB, .pkl, .parquet) go in .gitignore.

## Analysis quality

- Reproducible results: set random seeds, document data sources and versions.
- Charts have titles, axis labels, and legends. No default matplotlib gray.
- Statistical claims include confidence intervals or p-values where applicable.
- Output formats: prefer CSV for data, PNG/SVG for charts, PDF for reports.

## Dependencies

- requirements.txt with pinned versions.
- Separate requirements-dev.txt for development tools (jupyter, pytest, etc.).
- No unnecessary dependencies — stdlib first.

