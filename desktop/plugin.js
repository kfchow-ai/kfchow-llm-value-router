// KFChow LLM Value Router — desktop settings page (v1.0.13).
//
// Shows the DEPLOYED plugin version (from the gateway's plugin list) beside the
// LATEST release on GitHub, so the panel answers "what am I running, and is
// there anything newer?" without leaving Settings ▸ Plugins. The agent side's
// config_schema form folds in beneath this page as its "Agent settings"
// sub-page; saving there mirrors every key into ~/.hermes/jev/lane2_config.json.
//
// Plain ESM, no build step. Only @hermes/plugin-sdk + react are importable.

import { Button, host } from '@hermes/plugin-sdk'
import { useCallback, useEffect, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const PLUGIN_KEY = 'kfchow-llm-value-router'
const REPO = 'kfchow-ai/kfchow-llm-value-router'
const RELEASES_URL = `https://github.com/${REPO}/releases`
const LATEST_API = `https://api.github.com/repos/${REPO}/releases/latest`
const CACHE_TTL_MS = 60 * 60 * 1000

// Module-level cache: one GitHub round-trip per hour across mounts.
const _cache = { at: 0, data: null, error: null }

async function fetchDeployed() {
  const res = await host.request('plugins.manage', { action: 'list' })
  const rows = (res && Array.isArray(res.plugins)) ? res.plugins : []
  return rows.find(row => row.key === PLUGIN_KEY || row.name === PLUGIN_KEY) || null
}

async function fetchLatest(force) {
  if (!force && _cache.data && Date.now() - _cache.at < CACHE_TTL_MS) {
    return _cache
  }

  try {
    const res = await fetch(LATEST_API, { headers: { Accept: 'application/vnd.github+json' } })

    if (!res.ok) {
      throw new Error(`GitHub HTTP ${res.status}`)
    }

    _cache.data = await res.json()
    _cache.error = null
    _cache.at = Date.now()
  } catch (err) {
    // Offline / rate-limited / air-gapped: keep any earlier data, surface the error.
    _cache.error = err instanceof Error ? err.message : String(err)
    _cache.at = Date.now()
  }

  return _cache
}

function parts(version) {
  const match = String(version || '').replace(/^v/i, '').match(/\d+/g)

  return match ? match.map(Number) : []
}

/** -1 older, 0 equal, 1 newer; unparsable versions compare as equal. */
function compareVersions(a, b) {
  const left = parts(a)
  const right = parts(b)

  for (let i = 0; i < Math.max(left.length, right.length); i += 1) {
    const x = left[i] || 0
    const y = right[i] || 0

    if (x !== y) {
      return x < y ? -1 : 1
    }
  }

  return 0
}

function formatDate(value) {
  if (!value) {
    return ''
  }

  const date = new Date(value)

  return Number.isNaN(date.getTime()) ? '' : date.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric'
  })
}

function Label({ children }) {
  return jsx('span', {
    className: 'text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)',
    children
  })
}

function Value({ children }) {
  return jsx('span', {
    className: 'font-mono text-[length:var(--conversation-text-font-size)] font-semibold text-foreground',
    children
  })
}

function Row({ label, children }) {
  return jsxs('div', {
    className: 'flex items-baseline justify-between gap-4 py-1.5',
    children: [jsx(Label, { children: label }), children]
  })
}

function RouterVersionPage() {
  const [deployed, setDeployed] = useState(null)
  const [latest, setLatest] = useState(null)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(true)

  const load = useCallback(async (force = false) => {
    setBusy(true)
    setError(null)

    try {
      const [row, remote] = await Promise.all([fetchDeployed(), fetchLatest(force)])

      setDeployed(row)
      setLatest(remote.data)
      setError(remote.error)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }, [])

  useEffect(() => {
    void load(false)
  }, [load])

  const deployedVersion = deployed && deployed.version ? `v${deployed.version}` : 'unknown'
  const latestVersion = latest && latest.tag_name ? latest.tag_name : 'unknown'
  const comparison = latest && deployed && deployed.version
    ? compareVersions(deployed.version, latest.tag_name)
    : null

  let status = 'Cannot compare versions'
  let statusClass = 'text-(--ui-text-secondary)'

  if (comparison === 0) {
    status = 'Up to date'
    statusClass = 'text-(--ui-accent)'
  } else if (comparison === 1) {
    status = 'Local build ahead of GitHub'
    statusClass = 'text-(--ui-text-secondary)'
  } else if (comparison === -1) {
    status = 'Update available on GitHub'
    statusClass = 'text-(--ui-danger,#f87171)'
  }

  return jsxs('div', {
    className: 'flex flex-col gap-3',
    children: [
      jsxs('div', {
        className: 'flex flex-col overflow-hidden rounded-lg border border-(--ui-stroke-tertiary)',
        children: [
          jsxs(Row, {
            label: 'Deployed',
            children: [jsx(Value, { children: deployedVersion })]
          }),
          jsxs(Row, {
            label: 'Latest on GitHub',
            children: [
              jsxs('span', {
                className: 'inline-flex items-center gap-2',
                children: [
                  jsx(Value, { children: latestVersion }),
                  latest && latest.published_at
                    ? jsx(Label, { children: formatDate(latest.published_at) })
                    : null
                ]
              })
            ]
          }),
          jsxs(Row, {
            label: 'Installed as',
            children: [
              jsx(Label, {
                children: (deployed && (deployed.install_dir || deployed.name)) || 'not found in this profile'
              })
            ]
          })
        ]
      }),
      jsxs('div', {
        className: 'flex flex-wrap items-center gap-3',
        children: [
          jsxs('span', {
            className: `text-[length:var(--conversation-caption-font-size)] font-medium ${statusClass}`,
            children: [busy ? 'Checking…' : status]
          }),
          jsx(Button, {
            disabled: busy,
            onClick: () => void load(true),
            size: 'sm',
            variant: 'outline',
            children: busy ? 'Refreshing…' : 'Refresh'
          }),
          jsx('a', {
            className: 'inline-flex items-center rounded-md border border-(--ui-stroke-secondary) px-2.5 py-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary) transition-colors hover:bg-(--chrome-action-hover)',
            href: RELEASES_URL,
            rel: 'noopener noreferrer',
            target: '_blank',
            children: 'Release notes'
          })
        ]
      }),
      error
        ? jsx('p', {
            className: 'text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)',
            children: `Latest-version check failed: ${error}`
          })
        : null,
      jsxs('p', {
        className: 'text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)',
        children: [
          'Panel settings are the primary control surface: every key saved here is mirrored into ',
          jsx('span', { className: 'font-mono', children: '~/.hermes/jev/lane2_config.json' }),
          ' and read by the router on the next turn — no restart needed.'
        ]
      }),
      jsx('p', {
        className: 'text-[length:var(--conversation-caption-font-size)] text-(--ui-text-quaternary)',
        children: `Source: ${REPO}`
      })
    ]
  })
}

export function register(ctx) {
  // Feature-detected: older hosts without settings pages simply skip this half.
  ctx.registerSettingsPage?.({
    icon: 'graph',
    id: 'overview',
    render: () => jsx(RouterVersionPage, {}),
    title: 'KFChow LLM Value Router'
  })
}

export default { id: 'kfchow-llm-value-router', name: 'KFChow LLM Value Router', register }
