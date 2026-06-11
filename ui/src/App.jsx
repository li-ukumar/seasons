import React, { useState, useEffect, useCallback, useRef } from 'react'
import {
  Line, XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ResponsiveContainer, ComposedChart
} from 'recharts'

const API = ''  // proxied via vite to localhost:5050

async function fetchJson(path, options = {}) {
  const res = await fetch(`${API}${path}`, {
    cache: 'no-store',
    ...options,
    headers: {
      ...(options.headers || {}),
    },
  })
  if (!res.ok) throw new Error(`${path} failed: ${res.status}`)
  return res.json()
}

// ─── colours ────────────────────────────────────────────────────────────────
const C = {
  actual:   '#60a5fa',   // blue
  default:  '#f87171',   // red (failing forecast)
  holiday:  '#34d399',   // green (active signal)
  dormant:  '#3b82f6',   // muted blue (dormant)
  active:   '#fbbf24',   // amber (watching)
  surface:  '#1e2130',
  border:   '#2d3148',
  accent:   '#6366f1',
}

// ─── signal lifecycle ────────────────────────────────────────────────────────
function signalStage(d) {
  if (!d) return { label: 'Monitoring signal',        sub: 'No historical recurrence yet.',                              color: '#475569' }
  const { verdict, recurrence_count } = d
  if (verdict === 'regime') return {
    label: 'Recurring pattern detected',
    sub:   'Running validation before promotion.',
    color: '#34d399',
  }
  if (recurrence_count >= 1) return {
    label: 'Watching seasonal recurrence',
    sub:   'Similar pattern observed in a prior seasonal window.',
    color: '#fbbf24',
  }
  return { label: 'Monitoring signal', sub: 'No historical recurrence yet.', color: '#64748b' }
}

function Badge({ label, color }) {
  return (
    <span style={{
      background: color + '22', color, border: `1px solid ${color}44`,
      borderRadius: 4, padding: '2px 8px', fontSize: 12,
      fontWeight: 600, letterSpacing: '0.04em',
    }}>{label}</span>
  )
}

// ─── custom tooltip ─────────────────────────────────────────────────────────
function ForecastTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div style={{
      background: C.surface, border: `1px solid ${C.border}`,
      borderRadius: 8, padding: '10px 14px', fontSize: 13,
    }}>
      <p style={{ color: '#94a3b8', marginBottom: 6 }}>{label}</p>
      {payload.map(p => (
        <p key={p.name} style={{ color: p.color, marginBottom: 2 }}>
          {p.name}: <strong>{p.value != null ? p.value.toLocaleString() : '—'}</strong>
        </p>
      ))}
    </div>
  )
}

// ─── Panel A — Forecast ─────────────────────────────────────────────────────
function ForecastPanel({ chartData, inferenceView }) {
  const hasPromoted = (inferenceView?.promoted_features || []).length > 0
  const hasDormant  = (inferenceView?.dormant_features  || []).length > 0
  const isActive    = hasPromoted && !hasDormant
  const isDormant   = hasPromoted && hasDormant
  const isBaseline  = !hasPromoted

  const forecastColor = isActive ? C.holiday : isDormant ? C.dormant : C.default

  const bannerBg     = isActive ? '#052e1622' : isDormant ? '#0f172a44' : '#7f1d1d22'
  const bannerBorder = isActive ? '#34d39944' : isDormant ? '#3b82f655' : '#ef444444'
  const bannerColor  = isActive ? '#6ee7b7'   : isDormant ? '#93c5fd'   : '#fca5a5'
  const bannerText   = isActive
    ? '✅  Seasonal signal active — forecast tracking actual demand.'
    : isDormant
    ? '○  Signal validated and dormant — off-season. Forecast remains accurate.'
    : '⚠️  Baseline active — seasonal signal not yet verified.'

  return (
    <div style={{
      background: C.surface, border: `1px solid ${C.border}`,
      borderRadius: 12, padding: 24, marginBottom: 20,
      transition: 'all 0.5s ease',
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 14 }}>
        <h2 style={{ fontSize: 17, color: '#f1f5f9' }}>📦 Demand Forecast vs Actual</h2>
        <Badge
          label={isActive ? 'SIGNAL ACTIVE' : isDormant ? 'SIGNAL DORMANT' : 'BASELINE'}
          color={forecastColor}
        />
      </div>

      <div style={{
        background: bannerBg, border: `1px solid ${bannerBorder}`,
        borderRadius: 8, padding: '8px 16px', marginBottom: 14,
        fontSize: 13, color: bannerColor, transition: 'all 0.6s ease',
      }}>
        {bannerText}
      </div>

      <ResponsiveContainer width="100%" height={300}>
        <ComposedChart data={chartData} margin={{ top: 4, right: 20, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2d3d" />
          <XAxis dataKey="date" tick={{ fill: '#64748b', fontSize: 11 }} tickLine={false}
            interval={Math.max(1, Math.floor(chartData.length / 8))} />
          <YAxis tick={{ fill: '#64748b', fontSize: 11 }} tickLine={false} width={60} />
          <Tooltip content={<ForecastTooltip />} />
          <Legend wrapperStyle={{ fontSize: 13, paddingTop: 10 }}
            formatter={(v) => <span style={{ color: '#94a3b8' }}>{v}</span>} />
          <Line type="monotone" dataKey="actuals" name="Actual"
            stroke={C.actual} dot={false} strokeWidth={2} />
          <Line type="monotone" dataKey="predicted_active" name="Forecast"
            stroke={forecastColor} dot={false} strokeWidth={2.5}
            strokeDasharray={isBaseline ? '6 3' : undefined}
            strokeOpacity={isDormant ? 0.75 : 1} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

// ─── Signal chip ─────────────────────────────────────────────────────────────
function FeatureChip({ feature, status }) {
  const styles = {
    baseline: { bg: '#12141f',   border: C.border,      text: '#475569', icon: '✓', badge: null },
    active:   { bg: '#052e1633', border: '#34d39955',   text: '#6ee7b7', icon: '✓', badge: { label: 'ACTIVE',   color: C.holiday } },
    dormant:  { bg: '#0c1829',   border: '#3b82f633',   text: '#60a5fa', icon: '✓', badge: { label: 'DORMANT',  color: '#60a5fa' } },
    rejected: { bg: '#1c1917',   border: '#44403c33',   text: '#57534e', icon: '✗', badge: { label: 'REJECTED', color: '#78716c' } },
  }
  const s = styles[status] || styles.baseline
  return (
    <div style={{
      display: 'flex', alignItems: 'center', gap: 6,
      background: s.bg, border: `1px solid ${s.border}`,
      borderRadius: 7, padding: '5px 11px', transition: 'all 0.5s ease',
      opacity: status === 'rejected' ? 0.55 : 1,
    }}>
      <span style={{ color: s.text, fontSize: 11 }}>{s.icon}</span>
      <span style={{
        color: s.text, fontFamily: 'monospace', fontSize: 11,
        textDecoration: status === 'rejected' ? 'line-through' : 'none',
      }}>{feature}</span>
      {s.badge && (
        <span style={{
          background: s.badge.color + '22', color: s.badge.color,
          fontSize: 9, fontWeight: 700, padding: '1px 5px',
          borderRadius: 3, letterSpacing: '0.07em',
        }}>{s.badge.label}</span>
      )}
    </div>
  )
}

// ─── Panel C — Signal Trust State ───────────────────────────────────────────
function InferenceViewPanel({ inferenceView }) {
  const {
    baseline_features         = [],
    promoted_features         = [],
    currently_active_features = [],
    dormant_features          = [],
    rejected_features         = [],
    primary_candidate,
    trust_weight              = 0,
  } = inferenceView || {}

  const stage = signalStage(primary_candidate)
  const hasPromoted = promoted_features.length > 0
  const tw = Math.max(0, Math.min(1, trust_weight))
  const trustPct = Math.round(tw * 100)
  // Trust bar colour: grey when dormant, blue→green as trust rises
  const trustBarColor = tw < 0.15 ? '#1e3a5f'
    : tw < 0.5  ? '#0ea5e9'
    : tw < 0.85 ? '#10b981'
    : '#22c55e'

  return (
    <div style={{
      background: C.surface, border: `1px solid ${C.border}`,
      borderRadius: 12, padding: 24,
    }}>
      <h2 style={{ fontSize: 16, color: '#f1f5f9', marginBottom: 4 }}>🔭 Signal Trust State</h2>
      <p style={{ color: '#475569', fontSize: 12, marginBottom: 12, lineHeight: 1.5 }}>
        Promoted signals go dormant off-season. The model adjusts without retraining.
      </p>

      {/* Trust weight bar — only shown after promotion */}
      {hasPromoted && (
        <div style={{ marginBottom: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
            <span style={{ color: '#475569', fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.1em' }}>
              Seasonal trust weight
            </span>
            <span style={{ color: trustBarColor, fontSize: 11, fontFamily: 'monospace', fontWeight: 600 }}>
              {trustPct}%{tw < 0.15 ? ' · dormant' : tw > 0.85 ? ' · peak season' : ''}
            </span>
          </div>
          <div style={{ height: 6, background: '#0f172a', borderRadius: 3, overflow: 'hidden' }}>
            <div style={{
              height: '100%', width: `${trustPct}%`,
              background: `linear-gradient(90deg, #0ea5e9, ${trustBarColor})`,
              borderRadius: 3,
              transition: 'width 0.4s ease, background 0.4s ease',
            }} />
          </div>
          <p style={{ color: '#1e3a5f', fontSize: 10, margin: '4px 0 0', lineHeight: 1.4 }}>
            {tw < 0.15
              ? 'Off-season · blending 0% holiday signal'
              : `Blending ${trustPct}% holiday model + ${100 - trustPct}% baseline model`}
          </p>
        </div>
      )}

      {/* Pre-promotion: candidate under observation */}
      {!hasPromoted && primary_candidate && (
        <div style={{
          background: '#0d1117', border: `1px solid ${stage.color}33`,
          borderRadius: 8, padding: '12px 14px', marginBottom: 16,
        }}>
          <div style={{ color: '#334155', fontSize: 10, marginBottom: 6,
                        textTransform: 'uppercase', letterSpacing: '0.1em' }}>
            Under observation
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 4 }}>
            <span style={{ color: '#94a3b8', fontFamily: 'monospace', fontSize: 13 }}>
              {primary_candidate.feature}
            </span>
            <span style={{
              color: stage.color, fontSize: 11,
              background: stage.color + '1a', padding: '2px 9px', borderRadius: 9,
            }}>{stage.label}</span>
          </div>
          <p style={{ color: '#334155', fontSize: 11, margin: 0, lineHeight: 1.4 }}>{stage.sub}</p>
        </div>
      )}

      {/* ACTIVE */}
      {currently_active_features.length > 0 && (
        <div style={{ marginBottom: 14 }}>
          <div style={{ color: '#166534', fontSize: 10, marginBottom: 6,
                        textTransform: 'uppercase', letterSpacing: '0.1em' }}>
            Active
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {currently_active_features.map(f => <FeatureChip key={f} feature={f} status="active" />)}
          </div>
        </div>
      )}

      {/* DORMANT */}
      {dormant_features.length > 0 && (
        <div style={{ marginBottom: 14 }}>
          <div style={{ color: '#1e3a5f', fontSize: 10, marginBottom: 6,
                        textTransform: 'uppercase', letterSpacing: '0.1em' }}>
            Dormant — off-season
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 4 }}>
            {dormant_features.map(f => <FeatureChip key={f} feature={f} status="dormant" />)}
          </div>
          <p style={{ color: '#1e3a5f', fontSize: 10, margin: 0, lineHeight: 1.4 }}>
            Previously validated. Will reactivate when seasonal window returns.
          </p>
        </div>
      )}

      {/* REJECTED */}
      {rejected_features.length > 0 && (
        <div style={{ marginBottom: 14 }}>
          <div style={{ color: '#3f3a35', fontSize: 10, marginBottom: 6,
                        textTransform: 'uppercase', letterSpacing: '0.1em' }}>
            Evaluated and rejected
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {rejected_features.map(f => <FeatureChip key={f} feature={f} status="rejected" />)}
          </div>
        </div>
      )}

      {/* BASELINE */}
      <div style={{ paddingTop: 12, borderTop: `1px solid ${C.border}22` }}>
        <div style={{ color: '#1e293b', fontSize: 10, marginBottom: 6,
                      textTransform: 'uppercase', letterSpacing: '0.1em' }}>
          Baseline (always active)
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
          {baseline_features.map(f => <FeatureChip key={f} feature={f} status="baseline" />)}
        </div>
      </div>
    </div>
  )
}

// ─── Timeline compression ─────────────────────────────────────────────────
function buildBeats(entries) {
  const beats = []
  const seenStages = new Set()

  for (const entry of entries) {
    const promotions = entry.promotion_events || []
    const rejections = entry.rejection_events || []
    const decisions  = entry.decisions        || []

    if (promotions.length > 0) {
      beats.push({ type: 'promoted', entry })
      continue
    }

    const bannerRejection = rejections.find(r => r.feature === 'banner_red')
    if (bannerRejection) {
      beats.push({ type: 'rejected', entry, rej: bannerRejection })
      continue
    }

    const top = decisions[0]
    if (!top) continue
    const stage = signalStage(top)
    const key = `${stage.label}:${top.feature}`
    if (!seenStages.has(key)) {
      seenStages.add(key)
      beats.push({ type: 'watching', entry, top, stage })
    }
  }
  return beats
}

function TimelineCard({ beat }) {
  if (beat.type === 'promoted') {
    const ev = beat.entry.promotion_events[0]
    return (
      <div style={{
        background: '#052e1633', border: `1px solid ${C.holiday}44`,
        borderRadius: 10, padding: '14px 16px', marginBottom: 8,
      }}>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 8 }}>
          <span style={{ color: '#475569', fontSize: 11 }}>{beat.entry.simulation_date}</span>
          <Badge label="Signal promoted" color={C.holiday} />
        </div>
        <div style={{ color: C.holiday, fontWeight: 600, fontSize: 13, marginBottom: 6 }}>
          <span style={{ fontFamily: 'monospace' }}>{ev?.feature}</span> — promoted into active inference view
        </div>
        {ev?.validation && (
          <div style={{ fontSize: 12, color: '#64748b' }}>
            Forecast error:{' '}
            <span style={{ color: '#f87171' }}>{(ev.validation.before_mape * 100).toFixed(1)}%</span>
            {' '}<span style={{ color: '#94a3b8' }}>→</span>{' '}
            <span style={{ color: C.holiday }}>{(ev.validation.after_mape * 100).toFixed(1)}%</span>
            <span style={{ color: '#34d399', marginLeft: 6 }}>↓ {(ev.validation.improvement * 100).toFixed(1)}pp</span>
          </div>
        )}
      </div>
    )
  }

  if (beat.type === 'rejected') {
    return (
      <div style={{
        borderLeft: '2px solid #44403c44', padding: '4px 10px', marginBottom: 4,
      }}>
        <span style={{ color: '#334155', fontSize: 11 }}>{beat.entry.simulation_date}</span>
        {' '}
        <span style={{ color: '#44403c', fontSize: 11 }}>
          Rejected <span style={{ fontFamily: 'monospace' }}>{beat.rej?.feature}</span> — one-off spike
        </span>
      </div>
    )
  }

  const { top, stage, entry } = beat
  return (
    <div style={{
      display: 'flex', gap: 8, alignItems: 'center',
      padding: '3px 8px', marginBottom: 2,
      borderLeft: `2px solid ${stage.color}22`,
    }}>
      <span style={{ color: '#1e293b', fontSize: 11, minWidth: 80 }}>{entry.simulation_date}</span>
      <span style={{ color: '#334155', fontFamily: 'monospace', fontSize: 11 }}>{top.feature}</span>
      <span style={{ color: stage.color, fontSize: 11 }}>— {stage.label}</span>
    </div>
  )
}

function AgentPanel({ agentLog }) {
  const beats = buildBeats([...agentLog])
  return (
    <div style={{
      background: C.surface, border: `1px solid ${C.border}`,
      borderRadius: 12, padding: 24,
    }}>
      <h2 style={{ fontSize: 16, color: '#f1f5f9', marginBottom: 6 }}>📋 Signal Timeline</h2>
      <p style={{ color: '#475569', fontSize: 12, marginBottom: 14, lineHeight: 1.5 }}>
        Key moments as the system moves from monitoring → recurrence → promotion.
      </p>
      <div style={{ maxHeight: 440, overflowY: 'auto' }}>
        {beats.length === 0 ? (
          <p style={{ color: '#334155', fontSize: 13 }}>Advance the cursor to begin.</p>
        ) : (
          [...beats].reverse().map((beat, i) => <TimelineCard key={i} beat={beat} />)
        )}
      </div>
    </div>
  )
}

// ─── Cursor + Autoplay controls ──────────────────────────────────────────────
function CursorControls({ cursor, onAdvance, onReset, onSetIdx, totalDays, loading, playing, onTogglePlay }) {
  return (
    <div style={{
      display: 'flex', alignItems: 'center', gap: 10,
      background: C.surface, border: `1px solid ${C.border}`,
      borderRadius: 10, padding: '11px 16px', marginBottom: 20,
    }}>
      <span style={{ color: '#475569', fontSize: 13, minWidth: 100, flexShrink: 0 }}>
        📅 {cursor?.cursor_date || '—'}
      </span>

      <input
        type="range" min={0} max={totalDays - 1}
        value={cursor?.cursor_idx || 0}
        onChange={e => onSetIdx(parseInt(e.target.value))}
        style={{ flex: 1, accentColor: C.accent }}
      />

      <button onClick={onTogglePlay} style={{
        background: playing ? '#065f46' : C.accent, color: '#fff',
        border: 'none', borderRadius: 6, padding: '6px 14px',
        fontSize: 13, cursor: 'pointer', minWidth: 80, flexShrink: 0,
      }}>
        {playing ? '⏸ Pause' : '▶ Play'}
      </button>

      <button onClick={() => onAdvance(30)} disabled={loading || playing} style={{
        background: '#374151', color: '#e2e8f0', border: 'none',
        borderRadius: 6, padding: '6px 12px', fontSize: 13, cursor: 'pointer',
        opacity: (loading || playing) ? 0.4 : 1, flexShrink: 0,
      }}>+30d</button>

      <button onClick={() => onAdvance(7)} disabled={loading || playing} style={{
        background: '#374151', color: '#e2e8f0', border: 'none',
        borderRadius: 6, padding: '6px 10px', fontSize: 13, cursor: 'pointer',
        opacity: (loading || playing) ? 0.4 : 1, flexShrink: 0,
      }}>+7d</button>

      <button onClick={onReset} disabled={loading} style={{
        background: '#1f2937', color: '#64748b',
        border: `1px solid ${C.border}`, borderRadius: 6,
        padding: '6px 10px', fontSize: 13, cursor: 'pointer', flexShrink: 0,
      }}>↺</button>
    </div>
  )
}

// ─── App ─────────────────────────────────────────────────────────────────────
export default function App() {
  const [cursor,        setCursor]        = useState(null)
  const [chartData,     setChartData]     = useState([])
  const [agentLog,      setAgentLog]      = useState([])
  const [activePack,    setActivePack]    = useState('pack_default')
  const [totalDays,     setTotalDays]     = useState(1000)
  const [loading,       setLoading]       = useState(false)
  const [inferenceView, setInferenceView] = useState(null)
  const [playing,       setPlaying]       = useState(false)

  const playRef        = useRef(false)
  const cursorRef      = useRef(null)
  const totalRef       = useRef(1000)
  const refreshSeqRef  = useRef(0)
  const advancingRef   = useRef(false)
  const autoplayRef    = useRef(null)
  useEffect(() => { cursorRef.current  = cursor   }, [cursor])
  useEffect(() => { totalRef.current   = totalDays }, [totalDays])

  const applyCursor = useCallback((nextCursor) => {
    if (!nextCursor) return
    const merged = {
      ...(cursorRef.current || {}),
      ...nextCursor,
      total_days: nextCursor.total_days ?? cursorRef.current?.total_days ?? totalRef.current,
    }
    cursorRef.current = merged
    totalRef.current = merged.total_days || 1000
    setCursor(merged)
    setTotalDays(totalRef.current)
  }, [])

  const fetchDependentState = useCallback(async (seq) => {
    const [fc, ag, iv] = await Promise.all([
      fetchJson('/api/forecast'),
      fetchJson('/api/agent/log'),
      fetchJson('/api/inference-view'),
    ])

    if (seq !== refreshSeqRef.current) return null

    const rows = (fc.dates || []).map((d, i) => ({
      date: d,
      actuals: fc.actuals[i],
      predicted_active: fc.predicted_active[i],
    }))
    setChartData(rows)
    setActivePack(fc.active_pack || 'pack_default')
    setAgentLog(ag.entries || [])
    setInferenceView(iv)
    return fc
  }, [])

  const fetchAll = useCallback(async (knownCursor = null) => {
    const seq = ++refreshSeqRef.current
    try {
      const cu = knownCursor || await fetchJson('/api/cursor')
      if (seq !== refreshSeqRef.current) return cu
      applyCursor(cu)
      await fetchDependentState(seq)
      return cu
    } catch (e) { console.error('fetchAll failed', e) }
  }, [applyCursor, fetchDependentState])

  useEffect(() => { fetchAll() }, [fetchAll])

  const advanceOnce = useCallback(async (step = 30) => {
    if (advancingRef.current) return cursorRef.current
    advancingRef.current = true
    setLoading(true)
    try {
      const nextCursor = await fetchJson('/api/cursor/advance', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ step }),
      })
      applyCursor(nextCursor)
      await fetchAll(nextCursor)
      return nextCursor
    } finally {
      advancingRef.current = false
      setLoading(false)
    }
  }, [applyCursor, fetchAll])

  const handleReset = async () => {
    playRef.current = false; setPlaying(false)
    setLoading(true)
    try {
      const nextCursor = await fetchJson('/api/cursor/reset', { method: 'POST' })
      applyCursor(nextCursor)
      await fetchAll(nextCursor)
    } finally { setLoading(false) }
  }

  const handleSetIdx = async (idx) => {
    playRef.current = false; setPlaying(false)
    setLoading(true)
    try {
      const nextCursor = await fetchJson('/api/cursor/set', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ idx }),
      })
      applyCursor(nextCursor)
      await fetchAll(nextCursor)
    } catch (e) { console.error(e) }
    finally { setLoading(false) }
  }

  // ── Autoplay ───────────────────────────────────────────────────────────────
  const stopPlay = useCallback(() => {
    playRef.current = false; setPlaying(false)
    if (autoplayRef.current) {
      clearTimeout(autoplayRef.current)
      autoplayRef.current = null
    }
  }, [])

  const handleTogglePlay = useCallback(() => {
    if (playRef.current) { stopPlay(); return }
    playRef.current = true; setPlaying(true)
  }, [stopPlay])

  useEffect(() => {
    if (!playing) return undefined

    let cancelled = false

    const tick = async () => {
      if (cancelled || !playRef.current) return
      const cur = cursorRef.current
      if (cur && cur.cursor_idx >= totalRef.current - 1) { stopPlay(); return }

      const next = await advanceOnce(30)
      if (cancelled || !playRef.current) return
      if (next && next.cursor_idx >= totalRef.current - 1) {
        stopPlay()
        return
      }

      autoplayRef.current = setTimeout(tick, 950)
    }

    tick()
    return () => {
      cancelled = true
      if (autoplayRef.current) {
        clearTimeout(autoplayRef.current)
        autoplayRef.current = null
      }
    }
  }, [advanceOnce, playing, stopPlay])

  useEffect(() => () => stopPlay(), [stopPlay])

  return (
    <div style={{ maxWidth: 1100, margin: '0 auto', padding: '24px 20px' }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 24, color: '#f8fafc', letterSpacing: '-0.02em', marginBottom: 4 }}>
          🌿 Seasons
        </h1>
        <p style={{ color: '#64748b', fontSize: 13, lineHeight: 1.5 }}>
          Watch a seasonal signal go from monitoring → recurrence → promotion → dormant.
          The model adapts without retraining.
        </p>
      </div>

      <CursorControls
        cursor={cursor} onAdvance={advanceOnce} onReset={handleReset}
        onSetIdx={handleSetIdx} totalDays={totalDays} loading={loading}
        playing={playing} onTogglePlay={handleTogglePlay}
      />

      <ForecastPanel chartData={chartData} inferenceView={inferenceView} />

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20 }}>
        <InferenceViewPanel inferenceView={inferenceView} />
        <AgentPanel agentLog={agentLog} />
      </div>
    </div>
  )
}
