"""
Phase 5 Automated Verification Suite: Headless Streamlit `AppTest` (Page 1 & Page 2 Sliders)
and Project Documentation / Two-Page German Executive Summary Integrity Checks.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.config import DOCS_DIR, PROJECT_ROOT
from src.docs_pdf_generator import generate_german_executive_pdf


def test_documentation_and_german_summary_completeness() -> None:
    """
    Verify README.md and the 2-page German Executive Summary (.md and .pdf) exist and explicitly
    include all three mandatory job-interview justifications (500m LEP buffer, 15% slope, EEG/PPA).
    """
    readme_path = PROJECT_ROOT / "README.md"
    de_md_path = DOCS_DIR / "Projektzusammenfassung_DE.md"
    de_pdf_path = generate_german_executive_pdf()

    assert readme_path.exists() and readme_path.stat().st_size > 2_500
    assert de_md_path.exists() and de_md_path.stat().st_size > 4_000
    assert de_pdf_path.exists() and de_pdf_path.stat().st_size > 50_000

    # Verify PDF header and exact 2-page count (`/Count 2`)
    pdf_bytes = de_pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"/Count 2" in pdf_bytes

    # Verify German interview justification keywords in Projektzusammenfassung_DE.md
    de_text = de_md_path.read_text(encoding="utf-8")
    for required_term in (
        "500 m",
        "Landesentwicklungsplan",
        "15 %",
        "Rillenerosion",
        "EEG",
        "Corporate",
        "PPA",
        "Marktwertfaktor",
        "EPSG:25832",
    ):
        assert required_term in de_text, f"Missing interview term '{required_term}' in German summary"


def test_streamlit_app_page1_and_page2_headless() -> None:
    """
    Programmatically boot `app/app.py` via Streamlit `AppTest`, verify Page 1 (GIS Folium map)
    and Page 2 (Yield charts & interactive +/- 20% sensitivity sliders) render with 0 exceptions.
    """
    app_file = PROJECT_ROOT / "app" / "app.py"
    assert app_file.exists()

    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit Page 1 raised exception: {at.exception}"
    assert len(at.metric) >= 5

    # Switch sidebar navigation radio to Page 2: Yield & Financial Model
    at.sidebar.radio[0].set_value("Page 2: Yield & Financial Model").run()
    assert not at.exception, f"Streamlit Page 2 raised exception: {at.exception}"
    assert len(at.metric) >= 5

    # Adjust +/- 20% sensitivity sliders and verify live DCF recalculation succeeds
    at.sidebar.slider[1].set_value(-10).run()  # CAPEX -10%
    assert not at.exception
