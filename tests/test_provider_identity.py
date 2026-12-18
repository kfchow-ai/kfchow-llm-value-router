"""Provider-identity tests for the OpenCode Go URL mapping (v1.0.18).

The desktop app reaches OpenCode Go through the bare `custom` billing class
(provider `custom`, base_url https://opencode.ai/zen/go/v1), so the host's
provider label alone never names opencode-go. `_canon_provider` maps that
unambiguous endpoint to the known parked provider, keeping the skip
attributable (provider_not_eligible) without changing routing: opencode-go is
not in route_providers.

Run: HOME=$(mktemp -d) PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
"""
import importlib.machinery
import importlib.util
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PLUGIN = os.path.join(_REPO, "__init__.py")
_loader = importlib.machinery.SourceFileLoader("kfchow_llm_value_router_v1018", _PLUGIN)
_spec = importlib.util.spec_from_loader("kfchow_llm_value_router_v1018", _loader)
pl = importlib.util.module_from_spec(_spec)
sys.modules["kfchow_llm_value_router_v1018"] = pl
_loader.exec_module(pl)


def _cfg():
    return {
        "enabled": True, "mode": "live", "confidence_gate": 0.65,
        "route_providers": ["nous"], "escalate_providers": ["nous"],
        "rungs": {
            "nous": {
                "free": "deepseek/deepseek-v4.1-flash-1214",
                "flash": "deepseek/deepseek-v4.1-flash-1214",
                "mid": "anthropic/claude-haiku-5.5",
                "premium": "openai/gpt-6.1-terra",
            },
        },
    }


def test_bare_custom_with_opencode_go_url_is_opencode_go():
    got = pl._canon_provider(
        "custom", "https://opencode.ai/zen/go/v1", model="deepseek-v4.1-flash", cfg=_cfg())
    assert got == "opencode-go"


def test_opencode_go_url_trailing_slash_and_caps():
    got = pl._canon_provider(
        "custom", "HTTPS://OpenCode.ai/zen/go/v1/", model="deepseek-v4.1-flash", cfg=_cfg())
    assert got == "opencode-go"


def test_nous_url_mapping_is_unchanged():
    assert pl._canon_provider(
        "custom", "https://inference-api.nousresearch.com/v1",
        model="deepseek/deepseek-v4.1-flash-1214", cfg=_cfg()) == "nous"


def test_custom_colon_builtin_alias_still_resolves_without_url():
    assert pl._canon_provider("custom:nous", "", model="deepseek/deepseek-v4.1-flash-1214",
                              cfg=_cfg()) == "nous"


def test_opencode_go_stays_ineligible_as_a_parked_provider():
    f_src, e_src = pl._source_eligibility(_cfg(), "opencode-go", "deepseek-v4.1-flash")
    assert (f_src, e_src) == (False, False)


def test_bare_custom_with_no_url_is_not_inferred_from_the_unpinned_model():
    # No URL and no '<x>' suffix: the unpinned deepseek-v4.1-flash matches no rung
    # id exactly, so the label must stay `custom` (never guess a provider).
    assert pl._canon_provider("custom", "", model="deepseek-v4.1-flash", cfg=_cfg()) == "custom"
