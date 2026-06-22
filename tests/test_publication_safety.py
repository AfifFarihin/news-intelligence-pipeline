from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_publication_excludes_coursework_identifiers_and_raw_data() -> None:
    tracked_text_files = [
        path
        for path in PROJECT_ROOT.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and ".venv" not in path.parts
        and path.suffix in {".py", ".md", ".toml", ".yml", ".yaml", ".sql"}
    ]
    combined = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in tracked_text_files
        if path != Path(__file__)
    )

    student_identifier = "TP" + "076690"
    assert student_identifier not in combined
    ignore_rules = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/raw/*" in ignore_rules
    assert "outputs/models/*" in ignore_rules
