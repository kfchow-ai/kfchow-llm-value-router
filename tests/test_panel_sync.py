"""Offline tests for the v1.0.13 panel wiring + panel→JSON write-through.

No network, no live gateway. Run with a throwaway HOME:

    HOME=$(mktemp -d) PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
"""
import importlib.machinery
import importlib.util
import json
import os
import re
import stat
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PLUGIN = os.path.join(_REPO, "__init__.py")
_loader = importlib.machinery.SourceFileLoader("kfchow_llm_value_router_panel", _PLUGIN)
_spec = importlib.util.spec_from_loader("kfchow_llm_value_router_panel", _loader)
pl = importlib.util.module_from_spec(_spec)
sys.modules["kfchow_llm_value_router_panel"] = pl
_loader.exec_module(pl)


class FakeCtx:
    """Only keys present in `values` behave like a SAVED panel setting."""

    def __init__(self, values):
        self.values = values

    def get_config(self, key, default=None):
        return self.values.get(key, default)


@pytest.fixture
def cfg_path(tmp_path, monkeypatch):
    path = tmp_path / "jev" / "lane2_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mode": "live", "note": "keep me",
                                "rungs": {"nous": {"free": "old-free"}}}),
                    encoding="utf-8")
    monkeypatch.setattr(pl, "CONFIG_PATH", str(path))
    monkeypatch.setattr(pl, "_PLUGIN_CTX", None)
    return path


def _set_panel(monkeypatch, values):
    monkeypatch.setattr(pl, "_PLUGIN_CTX", FakeCtx(values))


# ---------------------------------------------------------- overlay semantics

def test_overlay_only_returns_saved_keys(monkeypatch):
    _set_panel(monkeypatch, {"mode": "shadow"})
    overlay = pl._panel_overlay()
    assert overlay == {"mode": "shadow"}
    assert "enabled" not in overlay and "rungs" not in overlay


def test_overlay_empty_dict_rungs_is_ignored(monkeypatch):
    _set_panel(monkeypatch, {"rungs": {}})
    assert pl._panel_overlay() == {}


def test_overlay_nonempty_rungs_replaces(monkeypatch):
    ladder = {"nous": {"free": "a", "flash": "b", "mid": "c", "premium": "d"}}
    _set_panel(monkeypatch, {"rungs": ladder})
    assert pl._panel_overlay() == {"rungs": ladder}


def test_broken_settings_read_is_fail_open(monkeypatch):
    class Boom:
        def get_config(self, key, default=None):
            raise RuntimeError("store gone")

    monkeypatch.setattr(pl, "_PLUGIN_CTX", Boom())
    assert pl._panel_overlay() == {}


# ------------------------------------------------------------- load + wiring

def test_load_config_wins_with_every_panel_key(cfg_path, monkeypatch):
    _set_panel(monkeypatch, {
        "enabled": False, "mode": "shadow", "confidence_gate": 0.42,
        "route_providers": ["nous"], "source_mode": "allowlist",
        "route_models": ["m1"], "free_model": "f", "flash_gate": 0.2,
        "flash_model": "fl", "mid_model": "mi", "escalate_enabled": False,
        "escalate_providers": ["nous"], "escalate_models": ["e"],
        "premium_model": "p", "escalate_confidence_gate": 0.9,
        "credit_probe": False, "send_excerpt": False, "excerpt_chars": 10,
    })
    cfg = pl._load_config()
    assert cfg["enabled"] is False and cfg["mode"] == "shadow"
    assert cfg["confidence_gate"] == 0.42 and cfg["source_mode"] == "allowlist"
    assert cfg["flash_gate"] == 0.2 and cfg["escalate_confidence_gate"] == 0.9
    assert cfg["credit_probe"] is False and cfg["send_excerpt"] is False
    assert cfg["excerpt_chars"] == 10 and cfg["premium_model"] == "p"


def test_unsaved_panel_keys_fall_through_to_json(cfg_path, monkeypatch):
    _set_panel(monkeypatch, {"mode": "shadow"})
    cfg = pl._load_config()
    assert cfg["mode"] == "shadow"          # panel wins
    assert cfg["confidence_gate"] == pl.DEFAULT_GATE   # JSON/default untouched
    assert cfg["rungs"] == {"nous": {"free": "old-free"}}


# ------------------------------------------------------------- write-through

def test_sync_mirrors_panel_values_and_preserves_unknown_keys(cfg_path, monkeypatch):
    _set_panel(monkeypatch, {"mode": "shadow", "premium_model": "p"})
    pl._load_config()
    on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert on_disk["mode"] == "shadow" and on_disk["premium_model"] == "p"
    assert on_disk["note"] == "keep me"                       # unknown key kept
    assert on_disk["rungs"] == {"nous": {"free": "old-free"}}
    assert stat.S_IMODE(os.stat(cfg_path).st_mode) == 0o600


def test_sync_replaces_rungs_wholesale(cfg_path, monkeypatch):
    ladder = {"nous": {"free": "new-free", "flash": "b", "mid": "c",
                       "premium": "d"}}
    _set_panel(monkeypatch, {"rungs": ladder})
    pl._load_config()
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["rungs"] == ladder


def test_sync_is_noop_when_nothing_changed(cfg_path, monkeypatch):
    before = cfg_path.read_text(encoding="utf-8")
    _set_panel(monkeypatch, {"mode": "live"})   # same value as the JSON
    pl._load_config()
    assert cfg_path.read_text(encoding="utf-8") == before
    assert list(cfg_path.parent.glob("*.bak-*")) == []


def test_sync_writes_a_backup_once(cfg_path, monkeypatch):
    _set_panel(monkeypatch, {"mode": "shadow"})
    pl._load_config()
    backups = list(cfg_path.parent.glob("*.bak-*"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text(encoding="utf-8"))["mode"] == "live"


def test_sync_failure_never_raises_into_turn(cfg_path, monkeypatch):
    _set_panel(monkeypatch, {"mode": "shadow"})

    def boom(data, path=None):
        raise OSError("disk full")

    monkeypatch.setattr(pl, "_write_json_atomic", boom)
    cfg = pl._load_config()          # must not raise
    assert cfg["mode"] == "shadow"   # in-memory overlay still applies


# ------------------------------------------------------------------ register

def test_register_applies_panel_at_startup(tmp_path, monkeypatch):
    path = tmp_path / "lane2_config.json"
    path.write_text(json.dumps({"mode": "live"}), encoding="utf-8")
    monkeypatch.setattr(pl, "CONFIG_PATH", str(path))

    registered = []

    class Ctx(FakeCtx):
        def register_middleware(self, kind, cb):
            registered.append(kind)

    pl.register(Ctx({"mode": "shadow"}))
    assert registered == ["llm_request", "llm_execution"]
    assert json.loads(path.read_text(encoding="utf-8"))["mode"] == "shadow"


# ------------------------------------------------------------------- version

def test_version_matches_manifest():
    import re

    text = open(os.path.join(_REPO, "plugin.yaml"), encoding="utf-8").read()
    manifest = re.search(r'^version:\s*"?([^"\n]+)"?', text, re.M).group(1).strip()
    assert pl.__version__ == manifest


# ------------------------------------------------- panel status line (v1.0.13)

def test_compare_versions():
    assert pl._compare_versions("1.0.13", "1.0.12") == 1
    assert pl._compare_versions("1.0.12", "v1.0.12") == 0
    assert pl._compare_versions("1.0.9", "1.0.10") == -1
    assert pl._compare_versions("", "") == 0


def test_status_payload_reports_deployed_and_latest(monkeypatch):
    monkeypatch.setattr(pl, "_latest_github_tag", lambda: "v1.0.12")
    pl._STATUS_CACHE["payload"] = None
    pl._STATUS_CACHE["at"] = 0.0
    payload = pl._panel_status_payload()
    assert payload["deployed"] == "v%s" % pl.__version__
    assert payload["latest_github"] == "v1.0.12"
    assert "ahead" in payload["state"]      # local 1.0.13 > GitHub 1.0.12


def test_status_payload_offline_is_explicit(monkeypatch):
    monkeypatch.setattr(pl, "_latest_github_tag", lambda: None)
    pl._STATUS_CACHE["payload"] = None
    pl._STATUS_CACHE["at"] = 0.0
    payload = pl._panel_status_payload()
    assert payload["latest_github"] is None
    assert "unknown" in payload["state"]


def test_publish_writes_only_on_change(monkeypatch):
    writes = []

    class Ctx(FakeCtx):
        def set_config(self, key, value):
            writes.append((key, value))
            self.values[key] = value

    ctx = Ctx({})
    monkeypatch.setattr(pl, "_PLUGIN_CTX", ctx)
    monkeypatch.setattr(pl, "_latest_github_tag", lambda: "v1.0.12")
    pl._STATUS_CACHE["payload"] = None
    pl._STATUS_CACHE["at"] = 0.0
    pl._publish_panel_status()
    pl._publish_panel_status()      # cached, already stored -> no second write
    assert len(writes) == 1 and writes[0][0] == "panel_status"
    assert writes[0][1]["deployed"] == "v%s" % pl.__version__


def test_publish_tolerates_host_without_writer(monkeypatch):
    monkeypatch.setattr(pl, "_PLUGIN_CTX", FakeCtx({}))   # no set_config
    monkeypatch.setattr(pl, "_latest_github_tag", lambda: "v1.0.12")
    pl._publish_panel_status()      # must not raise


def test_manifest_declares_panel_status_as_dict():
    text = open(os.path.join(_REPO, "plugin.yaml"), encoding="utf-8").read()
    assert re.search(r"^  panel_status:\n    type: dict", text, re.M)
