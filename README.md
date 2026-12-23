# kfchow-llm-value-router

![kfchow-llm-value-router: per-turn LLM model routing for Hermes Agent](assets/hero.png)

[![DOI](assets/doi-badge.svg)](https://doi.org/10.5281/zenodo.23186873)

> **Cite:** KFChow AI Lab (2026). *kfchow-llm-value-router: Jev-driven per-turn model routing for Hermes Agent, resolved from the KFChow AI Lab value leaderboard.* Zenodo. https://doi.org/10.5281/zenodo.23186873

Zenodo archives this project under the concept DOI
[10.5281/zenodo.23186873](https://doi.org/10.5281/zenodo.23186873). Archived
versions to date run from v1.0.3 (MIT) to
[v1.0.12](https://doi.org/10.5281/zenodo.24303761); the v1.0.19 deposit
(MITNC-1.0) follows the GitHub release.

The [KFChow AI Lab value leaderboard](https://kfchow.com/llm-value-leaderboard/?utm_source=github&utm_medium=readme&utm_campaign=router_to_llm)
is the ranking source for the resolver.

A Hermes plugin that classifies eligible turns and chooses a configured model
on the originating provider's ladder. It starts in **shadow mode**; live mode
requires an explicit configuration change.

Live on KFChow's gateway since 2026-11-16.

Developer: KFChow <hotline@kfchow.com>. Licensed under
[MITNC-1.0](LICENSE) (MIT + NO CLAUDE); earlier archived versions were MIT
(see [License](#license) below).

## Install

```bash
hermes plugins install kfchow-llm-value-router
```

The catalogue currently installs v1.0.6. Installing does not by itself configure
the classifier or switch on live routing; see [Install (plugin)](#install-plugin).

## Architecture

```text
Turn
  -> TypeSafe Jev System One classifier (eligible turns, once per turn)
  -> provider's configured ladder: free / flash / mid / premium
  -> credit probe for eligible premium escalation (fail-closed)
  -> on 401 / 404 / 429: host retry; router error hook, where supported
  -> failover: any routing error, timeout or missing rung leaves the
     original request unchanged (fail-open)
```

The supplied resolver derives candidate rungs from the leaderboard. An operator
must configure the rungs; the plugin does not automatically install the feed's
choices. Routing errors leave the original request available to the host. The
error-hook path is host-dependent; see the safety note below before using it.

## Telemetry report template

No production figures are published here. A report should contain aggregates
only, with both pools and the same recorded window:

```text
Window: since the live flip, 2026-11-16 13:45 HKT -> [run time HKT]
Free pool: n=[scored turns]; would_fire=[k] ([k/n]%, 95% Wilson CI [lower, upper]); applied=[count]
Paid pool: n=[scored turns]; would_fire=[k] ([k/n]%, 95% Wilson CI [lower, upper]); applied=[count]
Escalations (escalate_applied): [count], reported separately
Confidence bands: <0.35, 0.35-0.65, 0.65-0.80, >=0.80
```

Compute each interval from that pool's would-fire count and denominator.
Exclude replay, reapply, verification and harness rows as described in the
reporting procedure. The decision log does not provide a failover count;
do not infer one from escalation or rewrite counts. Do not publish prompt
excerpts or session identifiers.

**Error-hook safety:** on current hosts the error hook (v1.0.12+, unfixed as
of v1.0.19) may not see the host's
request envelope. If it is armed through the older envelope, its override can
replace the request payload with a model-only object and can apply in shadow
mode. Do not rely on router-managed auto-switch until a verified fix is
released. The host's own retry behaviour is separate.

## What it does

On the **first provider call of each turn** the plugin classifies the turn
once; the stored decision (including "no rewrite") is re-applied on every
later call of the same turn — tool-loop follow-ups and in-attempt retries
keep the routed model instead of silently reverting. The plugin:

1. checks eligibility — only providers you list in the config are ever
   touched (whatever default model you run, see *Source-agnostic ladder*
   below), and a turn is never "moved" onto the model it is already on;
2. asks a vendor classifier (TypeSafe "Jev", a 3–10s bounded call) which pool
   the turn belongs to (routine vs strong) and how confident it is;
3. in `shadow` mode (default): normal classification decisions are logged
   without a rewrite; in `live` mode: the model can be changed to a rung.
   The separate error-hook exception is described in the safety note;
4. conversely, when a turn starts on a **mid** rung and the classifier says it
   needs a strong model, the ESCALATION path can rewrite to the provider's
   premium rung — guarded by a credit probe that **fails closed** so an
   exhausted metered account never receives a doomed rewrite.

### The 4-tier ladder (v1.0.6)

One classify per turn → pool + confidence → exactly one tier:

| tier | condition | target rung |
|------|-----------|-------------|
| premium | pool=paid AND conf ≥ `escalate_confidence_gate` (default **0.80**) | provider's premium rung (credit-probed, fail-closed) |
| free | pool=free AND conf ≥ `confidence_gate` | provider's free rung |
| **flash** | pool=free AND `flash_gate` ≤ conf < `confidence_gate` (default band 0.35–0.65) | provider's **flash** rung — near-routine turns off the mid rung at a fraction of its price |
| mid (stay) | everything else | unchanged — pool=paid below the escalation gate NEVER downgrades |

`flash_gate` defaults to 0.35; the flash rung resolves per provider
(`rungs.<provider>.flash`, falling back to the flat `flash_model` key) like the
free rung. With no flash rung configured, this band stays unchanged. Flash
does not use the credit probe. Escalation uses the 0.80 gate by default; an
explicit `escalate_confidence_gate` override still wins.

Model rungs can be derived from the [KFChow value leaderboard](https://kfchow.com/llm-value-leaderboard/?utm_source=github&utm_medium=readme&utm_campaign=router_to_llm)
with the bundled resolver script. Configure the resolved rungs before use.

### Source-agnostic ladder (v1.0.7)

The ladder moves **both ways from whatever default model you run**: a premium-,
mid-, flash- or foreign-default install gets the same tiers on its own
provider's rungs, so a flash-default install is never left with a dead premium
rung. Eligibility is **provider match only**; `source_mode` narrows it:

| `source_mode` | eligible source models |
|---|---|
| `"any"` (default; also unset / null / empty) | every model on a listed provider (`route_providers` / `escalate_providers`); `route_models` / `escalate_models` are ignored |
| `"allowlist"` | exact v1.0.6 behaviour: the source must be listed in `route_models` (free lane) or `escalate_models` (escalation lane) |
| `["model-a", "model-b"]` | only those exact source models, on both lanes; `route_models` / `escalate_models` are ignored |

An unrecognised value falls back to `"allowlist"` (the conservative side: it
touches fewer turns, never more) and logs one warning per distinct value.

Guards for normal classifier-driven decisions: a turn already on a free model is **never
rewritten downward** (nothing below the free rung exists) — logged
`already_free_tier`; a paid-pool verdict below the escalation gate never
downgrades; and a turn is never moved onto the model it is already on — a
premium-default turn with a strong-model verdict stays put (logged
`already_on_target`, no credit probe spent), as does a flash-default turn
inside the flash band.

**Free is the default rung (v1.0.12).** A turn that starts on the provider's
free rung is *classified*, not skipped, so a hard verdict can route it **up**
the ladder: free pool 0.35–0.65 → flash, 0.65–0.80 → mid, paid ≥ 0.80 →
premium (credit-probed). An easy verdict holds on the free rung and is never
moved. Route-up is one-way — the free rung is the floor, never a target from a
free source. A paid-pool verdict below the escalation gate still stays put
(D7). Set `free_default_route_up: false` to restore the pre-v1.0.12
skip-before-classify behaviour.

**401/404/429 error hook (v1.0.12).** The plugin attempts to arm the next
configured rung after an eligible provider error. See the [error-hook safety
note](#architecture): current host-envelope and override defects mean this
path must not be relied on until a fix is verified.

**No egress without a configured rung (v1.0.12).** If no rung resolves for a
provider, the plugin skips the classifier entirely — **no vendor call and no
excerpt is sent** — and logs `no_rungs_configured`. Classification only ever
happens on an install that has a ladder to route to.

## Per-request kill switch (`X-KFC-Router`, v1.0.8)

A client can turn routing OFF for **its own request** — no config edit, no
restart, zero effect on any other turn. Clients that don't send the flag get
normal routing (the blast radius of the feature is one request). Two
interchangeable forms ride on the provider payload:

| Form | Example |
|---|---|
| HTTP header | `X-KFC-Router: off` |
| JSON body | `"metadata": {"router": "off"}` (or the top-level `"router": "off"`) |

Disabling values: `off`, `0`, `false`, `disable`, `disabled` (case-insensitive,
as is the header name). When the flag is set the router stands down completely:
no rewrite, **no classifier call** (no Jev spend on a turn you won't route), no
credit probe, one log row with `skip_reason: "disabled_by_request"` and
`applied: false`, and **no decision stored** — so a later callback of the turn
finds nothing to re-apply. An unknown value (`X-KFC-Router: banana`) is ignored
with no warning; the flag only ever turns routing OFF — the plugin-level switch
stays the `enabled` config key.

Because the middleware layer re-reads the flag from the payload on **every**
callback, a flag that appears on a later call of a turn also stops the
re-application of an earlier decision — the rewrite cannot reappear mid-turn.

## Safety & privacy (full details in [docs/SAFETY.md](docs/SAFETY.md))

- **Routing fail-open**: a classifier error, timeout or malformed answer
  returns `None`, leaving the request unchanged. The separate error-hook
  override has the limitations described in the [safety note](#architecture).
- **Shadow by default** for normal routing decisions; the error-hook override
  defect described above can still rewrite an armed request in shadow mode.
- **Credit probe fails closed**: escalation to a paid premium rung only fires
  when the metered lane answers a live probe; unknown state = no escalation.
  The flash tier never probes and never needs a key.
- **A normal routing rewrite stays with the originating provider**: rungs
  resolve per provider. The error-hook override is an exception to this guard
  until the defect described above is fixed.
- **Local decision log**: decision rows go to `~/.hermes/jev/lane2-live.jsonl`
  and may contain a prompt excerpt. The current code attempts mode 0600 only
  after writing and does not enforce it. The vendor classifier separately
  receives the excerpt by default; see the disclosure below.
- **`send_excerpt` toggle**: the classifier is sent turn shape features
  (counts, flags) plus, by default, a capped 1200-char excerpt of the last
  user message — this is load-bearing (shape-only scoring mislabels hard
  questions, measured 0.31 vs 1.00 accuracy). Set `"send_excerpt": false` in
  the config to keep task text out of BOTH the vendor call and the log;
  expect reduced routing accuracy.
- **Optional keys, never forced**: `JEVI_API_KEY` (vendor classifier) and
  `NOUS_API_KEY` (credit probe) are optional. Without them the plugin
  degrades safely — without the Jev key it routes nothing (fail-open);
  without the Nous key it simply never escalates on metered providers.
  Keys are read through Hermes' profile secret scope
  (`agent.secret_scope.get_secret`) by name — set them in your Hermes
  profile's `.env` (loaded at startup). On cores without the secret-scope
  module the read falls back to the process environment. The plugin never
  opens `.env`, `auth.json` or any credential file itself.

## Install (plugin)

**Option A — from the plugin catalog:**

```bash
hermes plugins install kfchow-llm-value-router
```

**Option B — direct from this repository's default branch:**

```bash
hermes plugins install kfchow-ai/kfchow-llm-value-router
```

This path bypasses the catalogue's reviewed pin and uses the repository's
current licence and branch tip. Inspect both before installing.

Then set the optional keys and copy the example config. A classifier key is
needed for routing; the Nous key enables its metered escalation probe.
From the installed plugin directory:

```bash
export JEVI_API_KEY=...    # vendor classifier — omit to run resolver-only
export NOUS_API_KEY=...    # credit probe — omit to disable escalation on metered providers
mkdir -p ~/.hermes/jev
cp examples/lane2_config.example.json ~/.hermes/jev/lane2_config.json
```

Config lives at `~/.hermes/jev/lane2_config.json` (honours `HERMES_HOME`).
Resolve your rungs before flipping anything to live:

```bash
python3 scripts/llm-rank-resolver.py        # writes ~/.hermes/jev/llm_rungs.json
python3 scripts/llm-rank-resolver.py --dry-run   # print only
```

Then fill the resolved ids into the `rungs` section per provider. Stays in
`shadow` until you set `"mode": "live"`.

## Install (skill — the method, without the plugin)

The repo also ships the leaderboard-to-rungs method as a standalone Hermes
skill, so you can use the resolver without the routing middleware:

```bash
# via a skills tap
hermes skills tap add kfchow-ai/kfchow-llm-value-router
hermes skills install kfchow-ai/kfchow-llm-value-router/skills/llm-value-leaderboard-rungs

# or single-repo install
hermes skills install kfchow-ai/kfchow-llm-value-router/skills/llm-value-leaderboard-rungs
```

## The KFChow value rule

premium = the highest AAII score among the **top-5 by value** on the
[KFChow value leaderboard](https://kfchow.com/llm-value-leaderboard/?utm_source=github&utm_medium=readme&utm_campaign=router_to_llm);
mid = the same rule under a configured price ceiling, so the rungs are
separated by price band rather than hand-picking.
The resolver re-derives them from the live feed every run and exits 1 —
keeping the last good file — whenever the feed cannot be parsed.

## FAQ — the traps we hit so you don't have to

**The feed parses but returns zero rows.**
The ranking lives in each RSS ITEM's `<description>`, not the channel-level
description (that's prose). Scope your parser to `<item>` first, then read
the description inside it.

**Paid models suddenly fail with HTTP 404.**
On at least one metered provider, credit exhaustion is a **404** ("requires
available credits"), not a 402. Don't build escalation logic that assumes an
empty balance looks like a payment-required error — probe the paid lane and
fail closed before escalating.

**A strong "thinking" model returns `content: null`.**
Reasoning-heavy models on some providers return the answer in a
`reasoning_content` field with `content: null`, and the endpoint requires a
session header (`x-opencode-session`) plus a real user agent. Read both
fields and send the headers before declaring the response empty.

**My free model id stopped working with no warning.**
Free-period ids expire silently. Never hardcode them — resolve from the
leaderboard feed on a cadence (it updates twice daily).

**Can I route between different providers in one rewrite?**
Normal routing uses the request's originating provider. The error-hook
override is not provider-bound as of v1.0.19; see the
[error-hook safety note](#architecture).

## Files

```
├── plugin.yaml                # manifest (provides_middleware: [llm_request, llm_execution])
├── __init__.py                # the middleware (request: classify+rewrite; execution: re-apply)
├── scripts/jev_client.py      # vendored vendor client (secret-scope key)
├── scripts/llm-rank-resolver.py  # feed -> rungs resolver
├── skills/llm-value-leaderboard-rungs/   # the method as a standalone skill
├── examples/lane2_config.example.json   # config template (shadow)
├── docs/SAFETY.md             # fail-open / fail-closed / disclosure contract
└── tests/                     # offline test suite (no network, no keys)
```

## Development

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
```

All tests are offline: the vendor call is exercised through a transport test
seam, the feed through fixture XML. Nothing in the suite touches a network or
a key.

## License

[MITNC-1.0](LICENSE) — MIT + NO CLAUDE. The MIT grant excludes Anthropic,
PBC and its tools and models: Section 2 reserves all rights against Excluded
Parties, including an express machine-readable text-and-data-mining opt-out.
Earlier archived versions — Zenodo v1.0.3 through v1.0.12 and the
[v1.0.18 tag](https://github.com/kfchow-ai/kfchow-llm-value-router/tree/v1.0.18)
— were distributed under MIT and remain so.
