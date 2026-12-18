"""Repository hygiene, public data attribution, secret/path scan, and audience tone checks."""

from __future__ import annotations

from pathlib import Path
import re

from noise_exposure.config import DATASET_CITATION_URL, PROJECT_ROOT

ATTRIBUTION_TARGETS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "docs" / "portfolio" / "portfolio-case-study.md",
    PROJECT_ROOT / "dashboard" / "index.html",
]

SCAN_DIRS = ["src", "scripts", "dashboard", "docs", "tests"]
SCAN_FILES = ["README.md", "pyproject.toml"]
TEXT_EXTENSIONS = {".py", ".js", ".html", ".css", ".md", ".toml", ".json", ".txt", ".csv"}

# Construct sensitive patterns dynamically so this file never triggers self-matches
STUDENT_ID = "2500" + "5521"
LOCAL_PATH_PATTERNS = [
    re.compile(r"(?i)[A-Za-z]:\\(?:Users|dev|Documents|Projects|home)"),
    re.compile(r"(?<![A-Za-z0-9:/])/(?:Users|home)/[A-Za-z0-9._-]+"),
]
SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(?:api_key|secret_key|access_token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{8,}['\"]"),
]


def _iter_scannable_files() -> list[Path]:
    files: list[Path] = []
    self_path = Path(__file__).resolve()
    for rel in SCAN_FILES:
        p = PROJECT_ROOT / rel
        if p.is_file():
            files.append(p)
    for rel_dir in SCAN_DIRS:
        base = PROJECT_ROOT / rel_dir
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            if p.resolve() == self_path:
                continue
            if "__pycache__" in p.parts or ".egg-info" in str(p):
                continue
            if p.suffix.lower() in TEXT_EXTENSIONS:
                files.append(p)
    return sorted(files)


def test_cdc_niosh_citation_url_present():
    """Verify exact CDC/NIOSH dataset URL is cited across all required deliverables."""
    for path in ATTRIBUTION_TARGETS:
        assert path.exists(), f"Expected deliverable missing: {path}"
        text = path.read_text(encoding="utf-8")
        assert DATASET_CITATION_URL in text, f"Exact CDC/NIOSH URL missing in {path}"


def test_no_secrets_student_id_or_local_paths():
    """Scan all new code, docs, dashboard, and tests for secrets, student ID, or local paths."""
    violations: list[str] = []
    for path in _iter_scannable_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(PROJECT_ROOT)

        if STUDENT_ID in text:
            violations.append(f"{rel}: contains student ID")

        for pat in SECRET_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append(f"{rel}: matches secret pattern ({m.group(0)[:12]}...)")

        for pat in LOCAL_PATH_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append(f"{rel}: matches local absolute path ({m.group(0)})")

    assert not violations, "Hygiene scan violations found:\n" + "\n".join(violations)


def _strip_code_and_urls(markdown_text: str) -> str:
    cleaned = re.sub(r"```[\s\S]*?```", " ", markdown_text)
    cleaned = re.sub(r"`[^`]*`", " ", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    return cleaned


def test_portfolio_first_person_skills_and_explainability():
    """Verify README and portfolio case study use first-person skills framing and explain modeling decisions."""
    readme_path = PROJECT_ROOT / "README.md"
    case_path = PROJECT_ROOT / "docs" / "portfolio" / "portfolio-case-study.md"

    for path in (readme_path, case_path):
        assert path.exists(), f"Missing portfolio doc: {path}"
        text = path.read_text(encoding="utf-8")
        prose = _strip_code_and_urls(text)
        assert re.search(r"\b(I|my)\b", prose), f"Expected first-person voice in {path.name}"

        lower = text.lower()
        for kw in ("chi-square", "nora", "naics", "target encoding", "recall", "mae"):
            assert kw in lower, f"Expected explainability keyword '{kw}' in {path.name}"


def test_workspace_clean_gitignore_and_pyproject():
    """Verify no stray Chromium debug.log, .gitignore exists, and pyproject.toml omits managed=false."""
    assert not (PROJECT_ROOT / "debug.log").exists(), "Unexpected debug.log found in workspace root"
    assert (PROJECT_ROOT / ".gitignore").is_file(), "Missing .gitignore in workspace root"
    pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "managed = false" not in pyproject_text, "pyproject.toml should not hardcode 'managed = false'"
