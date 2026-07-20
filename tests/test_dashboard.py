"""Tests for the FastAPI dashboard app."""


def test_app_imports():
    """Verify the FastAPI app imports without error."""
    from dashboard.app import app
    assert app is not None
    assert app.title == "Futures Sim Dashboard"
