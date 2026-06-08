from __future__ import annotations

from pathlib import Path

HTML_PATH = Path("static/index.html")
REQUIRED_SNIPPETS = [
    "id=\"modelForm\"",
    "id=\"clientForm\"",
    "id=\"csvForm\"",
    "fetch('/upload-model'",
    "fetch('/predict'",
    "fetch('/predict-from-csv'",
]


def main() -> None:
    html = HTML_PATH.read_text(encoding="utf-8")
    missing = [snippet for snippet in REQUIRED_SNIPPETS if snippet not in html]
    if missing:
        raise SystemExit(f"Frontend check failed. Missing snippets: {missing}")
    if "TODO" in html:
        raise SystemExit("Frontend check failed. TODO found in static/index.html")
    print("Frontend check passed")


if __name__ == "__main__":
    main()

