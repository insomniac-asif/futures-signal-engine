"""Tests for notification and Discord alert modules."""

from datetime import datetime
from unittest.mock import patch, MagicMock
from zoneinfo import ZoneInfo

import pytest

from src.alerts.notifier import notify_signal, notify_risk_alert, notify_custom, _send_desktop
from src.alerts.discord import send_signal_alert, send_risk_alert, send_daily_summary, _send_webhook
from src.signals.models import Direction, SetupType, Signal

ET = ZoneInfo("US/Eastern")


def _make_signal(score: float = 4.0) -> Signal:
    return Signal(
        timestamp=datetime(2026, 3, 14, 10, 0, tzinfo=ET),
        instrument="ES",
        setup_type=SetupType.ORB,
        direction=Direction.LONG,
        entry_price=5910.0,
        stop_price=5905.0,
        target_price=5920.0,
        risk_reward=2.0,
        conviction_score=score,
        notes="Test signal",
        risk_dollars=250,
    )


class TestNotifier:
    """Test desktop notification dispatcher."""

    def test_notify_signal_no_crash(self):
        """Should not crash even if plyer is unavailable."""
        sig = _make_signal(3.5)
        notify_signal(sig, sound=False)

    def test_notify_high_score_with_sound(self):
        sig = _make_signal(4.5)
        notify_signal(sig, sound=True)

    def test_notify_risk_alert(self):
        notify_risk_alert("STOP TRADING", "Daily loss limit hit")

    def test_notify_custom(self):
        notify_custom("Test", "This is a test notification")

    def test_send_desktop_fallback(self):
        """Should fall back to print when plyer and notify-send unavailable."""
        with patch("src.alerts.notifier._PLYER_AVAILABLE", False):
            with patch("subprocess.run", side_effect=FileNotFoundError):
                _send_desktop("Test Title", "Test Message")


class TestDiscord:
    """Test Discord webhook alerts."""

    def test_no_webhook_returns_false(self):
        sig = _make_signal()
        result = send_signal_alert(sig, webhook_url=None)
        assert result is False

    def test_send_signal_alert_builds_payload(self):
        """Verify the payload structure without actually sending."""
        sig = _make_signal()

        with patch("src.alerts.discord._send_webhook", return_value=True) as mock:
            result = send_signal_alert(sig, webhook_url="https://fake.url")
            assert result is True
            mock.assert_called_once()
            payload = mock.call_args[0][1]
            assert "embeds" in payload
            embed = payload["embeds"][0]
            assert "ES LONG" in embed["title"]
            assert embed["color"] == 0x00E676

    def test_send_short_signal_red(self):
        sig = _make_signal()
        sig.direction = Direction.SHORT

        with patch("src.alerts.discord._send_webhook", return_value=True) as mock:
            send_signal_alert(sig, webhook_url="https://fake.url")
            embed = mock.call_args[0][1]["embeds"][0]
            assert embed["color"] == 0xFF5252

    def test_send_risk_alert(self):
        with patch("src.alerts.discord._send_webhook", return_value=True) as mock:
            result = send_risk_alert("STOP", "Max loss hit", "critical", webhook_url="https://fake.url")
            assert result is True
            embed = mock.call_args[0][1]["embeds"][0]
            assert embed["color"] == 0xFF5252

    def test_send_risk_alert_warning(self):
        with patch("src.alerts.discord._send_webhook", return_value=True) as mock:
            send_risk_alert("Caution", "Approaching limit", "warning", webhook_url="https://fake.url")
            embed = mock.call_args[0][1]["embeds"][0]
            assert embed["color"] == 0xFFD740

    def test_send_daily_summary(self):
        stats = {"net_pnl": 500, "total_trades": 3, "win_rate": 0.67, "profit_factor": 2.5}
        with patch("src.alerts.discord._send_webhook", return_value=True) as mock:
            result = send_daily_summary(stats, webhook_url="https://fake.url")
            assert result is True
            embed = mock.call_args[0][1]["embeds"][0]
            assert embed["color"] == 0x00E676  # Green for positive P&L

    def test_daily_summary_negative(self):
        stats = {"net_pnl": -200, "total_trades": 2, "win_rate": 0.0, "profit_factor": 0}
        with patch("src.alerts.discord._send_webhook", return_value=True) as mock:
            send_daily_summary(stats, webhook_url="https://fake.url")
            embed = mock.call_args[0][1]["embeds"][0]
            assert embed["color"] == 0xFF5252  # Red for negative

    def test_webhook_failure_returns_false(self):
        import urllib.error
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("fail")):
            result = _send_webhook("https://fake.url", {"test": True})
            assert result is False


class TestTradovateImport:
    """Test Tradovate CSV import."""

    def test_import_basic_csv(self, tmp_path):
        from scripts.import_trades import import_trades

        csv_content = """Fill Time,Contract,B/S,Qty,Price,P&L
2026-03-14 10:00:00,ESH6,B,1,5900.00,250.00
2026-03-14 10:30:00,ESH6,S,1,5910.00,-100.00
"""
        csv_path = tmp_path / "test_export.csv"
        csv_path.write_text(csv_content)
        db_path = tmp_path / "import_test.db"

        count = import_trades(str(csv_path), setup_type="ORB", db_path=str(db_path))
        assert count == 2

    def test_import_dry_run(self, tmp_path):
        from scripts.import_trades import import_trades

        csv_content = """Fill Time,Contract,B/S,Qty,Price
2026-03-14 10:00:00,NQH6,B,2,20500.00
"""
        csv_path = tmp_path / "dry.csv"
        csv_path.write_text(csv_content)

        count = import_trades(str(csv_path), dry_run=True)
        assert count == 1

    def test_import_missing_file(self, tmp_path):
        from scripts.import_trades import import_trades
        count = import_trades(str(tmp_path / "nonexistent.csv"))
        assert count == 0

    def test_normalize_instrument(self):
        from scripts.import_trades import normalize_instrument
        assert normalize_instrument("ESH6") == "ES"
        assert normalize_instrument("NQM6") == "NQ"
        assert normalize_instrument("GCJ6") == "GC"

    def test_normalize_direction(self):
        from scripts.import_trades import normalize_direction
        assert normalize_direction("B") == "LONG"
        assert normalize_direction("Buy") == "LONG"
        assert normalize_direction("S") == "SHORT"
        assert normalize_direction("Sell") == "SHORT"
