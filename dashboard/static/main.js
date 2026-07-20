// ═══════════════════════════════════════════════════════════════
// Asif's Futures Signals v3.4 — Professional Trading Dashboard
// Vanilla JS SPA — No frameworks
// ═══════════════════════════════════════════════════════════════

// ─── State ─────────────────────────────────────────────────────
let currentTab = 'signals';
let refreshInterval = null;
const REFRESH_MS = 30000;
const STARTING_BALANCE = 50000;
const MAX_DRAWDOWN = 2000;

// Chart instances
let equityChart = null;

// ─── Helpers: R:R color + EV display ──────────────────────────
function formatRR(value) {
    const v = parseFloat(value) || 0;
    const cls = v >= 2.0 ? 'rr-good' : v >= 1.0 ? 'rr-ok' : 'rr-weak';
    return `<span class="${cls}">${v.toFixed(1)}x</span>`;
}
function formatEV(wr, rr) {
    if (!wr || !rr || rr <= 0) return '';
    const w = wr / 100;
    const ev = (w * rr) - (1 - w);
    if (ev <= 0) return `<span class="ev-neg">EV: ${ev.toFixed(3)}</span>`;
    return `<span class="ev-pos">EV: +${ev.toFixed(3)}/risk</span>`;
}

// Previous states for alert detection
let prevInstrumentStates = {};

// Refresh age tracking
let _lastRefreshTime = Date.now();

// AI explanation cache
const tradeExplanations = {};

// Cached data
let _cachedInstruments = null;
let _cachedScorecard = null;
let _cachedBrain = null;
let _cachedPayout = null;
let _cachedEvalConfig = null;
let _cachedEnrichment = {};
let _cachedMarketContext = null;
const _priceTimeMeta = {};  // instrument -> { source, time_str }

// ─── Init ──────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);

function init() {
    setupTabs();
    setupModal();
    updateClock();
    setInterval(updateClock, 1000);
    setInterval(_tickRefreshAge, 1000);

    // Initial data fetch
    fetchStatus();
    fetchScorecard();
    fetchInstrumentPrices();
    fetchPayout();
    fetchEvalConfig();
    fetchDrawdown();
    fetchRecentSignals();
    fetchMarketContext();

    // Polling
    setInterval(fetchStatus, 15000);
    setInterval(fetchScorecard, 15000);
    setInterval(fetchInstrumentPrices, 15000);
    setInterval(fetchPayout, 60000);
    setInterval(fetchEvalConfig, 60000);
    setInterval(fetchDrawdown, 15000);
    setInterval(fetchRecentSignals, 30000);
    setInterval(fetchMarketContext, 60000);

    // Load default tab
    loadTab('signals');
    startAutoRefresh();

    requestNotificationPermission();
}

// ─── Tab System ────────────────────────────────────────────────
function setupTabs() {
    document.querySelectorAll('.tab').forEach(btn => {
        btn.addEventListener('click', () => {
            const tab = btn.dataset.tab;
            if (tab === currentTab) return;
            document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            loadTab(tab);
        });
    });
}

function loadTab(name) {
    currentTab = name;
    const app = document.getElementById('app');

    switch (name) {
        case 'signals':    loadSignalsTab(); break;
        case 'trades':     loadTradesTab(); break;
        case 'performance': loadPerformanceTab(); break;
        case 'settings':   loadSettingsTab(); break;
        default:           app.innerHTML = '<div class="empty-state">Unknown tab</div>';
    }
}

// ─── Modal ─────────────────────────────────────────────────────
function setupModal() {
    const overlay = document.getElementById('modal-overlay');
    document.getElementById('modal-close').addEventListener('click', closeModal);
    overlay.addEventListener('click', (e) => { if (e.target === overlay) closeModal(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });
}

function openModal(html) {
    document.getElementById('modal-body').innerHTML = html;
    document.getElementById('modal-overlay').classList.remove('hidden');
}

function closeModal() {
    document.getElementById('modal-overlay').classList.add('hidden');
    document.getElementById('modal-body').innerHTML = '';
}

// ─── Header: Status, Clock, Prices ────────────────────────────
async function fetchStatus() {
    try {
        const data = await fetchJSON('/api/status');
        if (!data) return;

        const dot = document.getElementById('status-dot');
        const label = document.getElementById('status-label');

        const runtime = data.runtime || data;
        const market = data.market || data;
        const state = (runtime.state || data.state || '').toLowerCase();

        dot.className = 'status-dot';
        if (['running', 'online', 'active', 'trading_enabled', 'ready'].includes(state)) {
            dot.classList.add('online');
            label.textContent = 'Online';
        } else if (['degraded', 'warning'].includes(state)) {
            dot.classList.add('degraded');
            label.textContent = 'Degraded';
        } else {
            dot.classList.add('offline');
            label.textContent = state || 'Offline';
        }

        // Session badge
        const badge = document.getElementById('session-badge');
        const sessionEl = document.getElementById('session-text');
        const isRth = market.is_rth || data.is_rth;
        const sessionName = market.session || data.session;

        if (isRth) {
            sessionEl.textContent = 'RTH';
            badge.className = 'session-badge rth';
        } else if (sessionName) {
            sessionEl.textContent = sessionName.toUpperCase();
            badge.className = 'session-badge eth';
        } else {
            sessionEl.textContent = 'CLOSED';
            badge.className = 'session-badge';
        }
    } catch (err) { /* silent */ }
}

async function fetchInstrumentPrices() {
    try {
        const response = await fetchJSON('/api/instruments');
        if (!response) return;

        const instruments = response.instruments || (Array.isArray(response) ? response : []);
        _cachedInstruments = instruments;
        _cachedBrain = response.brain || {};

        // Update header prices + source labels
        for (const inst of instruments) {
            const valEl = document.querySelector(`#hp-${inst.instrument} .hp-value`);
            const srcEl = document.querySelector(`#hp-${inst.instrument} .hp-source`);
            if (valEl && inst.current_price) {
                valEl.textContent = formatPrice(inst.current_price);
            }
            if (srcEl) {
                const { src } = _parsePriceTime(inst.price_time);
                srcEl.textContent = src;
                _priceTimeMeta[inst.instrument] = inst.price_time || '';
            }
        }

        // Check for new signals
        checkForNewSignals(instruments);

        // Refresh signals tab if active
        if (currentTab === 'signals') {
            renderSignalsTab(response);
        }
    } catch (err) { /* silent */ }
}

function updateClock() {
    const now = new Date();
    const opts = { timeZone: 'America/New_York', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false };
    try {
        document.getElementById('clock').textContent = now.toLocaleTimeString('en-US', opts);
    } catch {
        const h = String(now.getHours()).padStart(2, '0');
        const m = String(now.getMinutes()).padStart(2, '0');
        const s = String(now.getSeconds()).padStart(2, '0');
        document.getElementById('clock').textContent = `${h}:${m}:${s}`;
    }
}

// ─── Daily Scorecard ───────────────────────────────────────────
async function fetchScorecard() {
    try {
        const data = await fetchJSON('/api/daily-scorecard');
        if (!data) return;
        _cachedScorecard = data;

        // If signals tab is active, update the sidebar
        if (currentTab === 'signals') {
            updateStatsSidebar(data);
        }
    } catch (e) { /* silent */ }
}

async function fetchPayout() {
    try {
        const data = await fetchJSON('/api/payout');
        if (!data) return;
        _cachedPayout = data;
        // Refresh sidebar if signals tab is active
        if (currentTab === 'signals' && _cachedScorecard) {
            updateStatsSidebar(_cachedScorecard);
        }
    } catch (e) { /* silent — payout endpoint may not be available */ }
}

// ─── Eval Config ──────────────────────────────────────────────
async function fetchEvalConfig() {
    try {
        const data = await fetchJSON('/api/eval-config');
        if (!data) return;
        _cachedEvalConfig = data;
        // Also check instrument_states for eval_config (written by sim_watcher)
    } catch (e) { /* silent */ }
}

// ─── Drawdown Panel ────────────────────────────────────────────
let _cachedDrawdown = null;

async function fetchDrawdown() {
    try {
        const data = await fetchJSON('/api/drawdown');
        if (!data) return;
        _cachedDrawdown = data;
        renderDrawdownPanel(data);
    } catch (e) { /* silent */ }
}

function renderDrawdownPanel(dd) {
    const panel = document.getElementById('drawdown-panel');
    if (!panel) return;

    const status = dd.status || 'SAFE';
    const combinedPnl = dd.combined_pnl || 0;
    const realizedPnl = dd.realized_pnl || 0;
    const unrealizedPnl = dd.unrealized_pnl || 0;
    const blowCount = dd.blow_count || 0;
    const cleanStreak = dd.clean_streak_days || 0;

    // Progress bar: $0 to -$2000, clamp
    const MAX_DD = 2000;
    const usedAbs = Math.min(MAX_DD, Math.abs(Math.min(0, combinedPnl)));
    const pct = (usedAbs / MAX_DD) * 100;
    const barClass = pct < 50 ? 'dd-bar-safe' : pct < 75 ? 'dd-bar-warning' : 'dd-bar-blown';

    let bannerHtml = '';
    if (status === 'BLOWN') {
        bannerHtml = `<div class="dd-blown-banner">ACCOUNT BLOWN — Resetting...</div>`;
    } else if (status === 'WARNING') {
        const buf = dd.remaining_to_blow != null ? dd.remaining_to_blow : (MAX_DD - usedAbs);
        bannerHtml = `<div class="dd-warning-banner">DRAWDOWN WARNING: ${formatCurrency(combinedPnl)} | ${formatCurrency(buf)} buffer remaining</div>`;
    }

    const blowLine = blowCount > 0
        ? `<span class="dd-blow-count">Blown: ${blowCount}x | Clean streak: ${cleanStreak}d</span>`
        : `<span class="dd-clean">Clean streak: ${cleanStreak}d</span>`;

    panel.className = `drawdown-panel${status === 'BLOWN' ? ' dd-status-blown' : status === 'WARNING' ? ' dd-status-warning' : ''}`;
    panel.innerHTML = `
        ${bannerHtml}
        <div class="dd-body">
            <div class="dd-pnl-main ${combinedPnl >= 0 ? 'profit' : 'loss'}">${formatCurrency(combinedPnl)}</div>
            <div class="dd-breakdown">Realized: ${formatCurrency(realizedPnl)} | Unrealized: ${formatCurrency(unrealizedPnl)}${
                dd.per_instrument_upnl && Object.keys(dd.per_instrument_upnl).length > 0
                ? ' (' + Object.entries(dd.per_instrument_upnl).map(([k,v]) => `${k}: ${formatCurrency(v)}`).join(', ') + ')'
                : ''
            }</div>
            <div class="dd-bar-wrap">
                <div class="dd-bar-track">
                    <div class="dd-bar-fill ${barClass}" style="width:${pct.toFixed(1)}%"></div>
                    <div class="dd-bar-marker warn-marker" style="left:75%" title="-$1,500 warning"></div>
                    <div class="dd-bar-marker blow-marker" style="left:100%" title="-$2,000 blown"></div>
                </div>
                <div class="dd-bar-labels">
                    <span>$0</span>
                    <span style="position:absolute;left:75%;transform:translateX(-50%)">-$1,500</span>
                    <span style="margin-left:auto">-$2,000</span>
                </div>
            </div>
            ${blowLine}
        </div>
    `;
}

// ─── Recent Signals (persisted from analytics DB) ─────────────
let _cachedRecentSignals = [];

async function fetchRecentSignals() {
    try {
        const data = await fetchJSON('/api/signals/latest');
        if (data && data.signals) {
            _cachedRecentSignals = data.signals.slice(0, 10);
        }
    } catch (e) { /* silent */ }
}

function renderRecentSignalsBar() {
    if (!_cachedRecentSignals.length) return '';
    const items = _cachedRecentSignals.map(s => {
        const dir = s.direction === 'LONG' ? '🟢' : '🔴';
        const inst = s.instrument || '';
        const setup = (s.setup_type || s.strategy || '').replace(/_/g, ' ');
        const tier = s.tier || '';
        const time = (s.timestamp || '').split('T')[1]?.slice(0, 5) || '';
        const action = s.action || '';
        const cls = action === 'entered' ? 'signal-entered' : '';
        return `<span class="recent-signal ${cls}" title="${setup} ${action}">${dir} ${inst} ${setup} T${tier} ${time}</span>`;
    }).join(' ');
    return `<div class="recent-signals-bar"><span class="rs-label">Recent:</span> ${items}</div>`;
}

async function fetchMarketContext() {
    try {
        const data = await fetchJSON('/api/market-context');
        if (data) _cachedMarketContext = data;
    } catch (e) { /* silent */ }
}

// ─── Replay Section (Last 24h) ────────────────────────────────
async function toggleReplaySection(btn) {
    const container = document.getElementById('replay-section');
    if (!container) return;
    if (container.style.display !== 'none') {
        container.style.display = 'none';
        btn.textContent = 'Last 24h';
        return;
    }
    btn.textContent = 'Loading...';
    try {
        const data = await fetchJSON('/api/signals/recent?limit=50');
        const signals = (data && data.signals) ? data.signals : (Array.isArray(data) ? data : []);
        if (!signals.length) {
            container.innerHTML = '<div style="color:var(--text-muted);font-size:11px;padding:6px 0;">No recent signals found.</div>';
        } else {
            container.innerHTML = signals.map(renderReplayCard).join('');
        }
        container.style.display = 'block';
        btn.textContent = 'Hide';
    } catch (e) {
        container.innerHTML = '<div style="color:var(--red);font-size:11px;padding:6px 0;">Failed to load replay data.</div>';
        container.style.display = 'block';
        btn.textContent = 'Last 24h';
    }
}

function renderReplayCard(s) {
    const dir = (s.direction || '').toUpperCase();
    const dirColor = dir === 'LONG' ? 'var(--green)' : 'var(--red)';
    const inst = esc(s.instrument || '');
    const setup = esc((s.signal_mode || s.strategy || '').replace(/_/g, ' '));
    const entry = s.entry_price ? formatPrice(s.entry_price) : '\u2014';
    const stop = s.stop_price ? formatPrice(s.stop_price) : '\u2014';
    const target = s.target_price ? formatPrice(s.target_price) : '\u2014';
    const rr = s.risk_reward ? parseFloat(s.risk_reward).toFixed(1) + 'x' : '\u2014';
    const timeStr = esc((s.timestamp || '').split('T')[1]?.slice(0, 5) || (s.timestamp || '').slice(0, 16) || '');
    const outcome = (s.outcome || '').toUpperCase();
    let outcomeClass = 'replay-unknown';
    let outcomeColor = 'var(--text-dim)';
    let outcomeLabel = '';
    if (outcome === 'WIN') { outcomeClass = 'replay-win'; outcomeColor = 'var(--green)'; outcomeLabel = 'W'; }
    else if (outcome === 'LOSS') { outcomeClass = 'replay-loss'; outcomeColor = 'var(--red)'; outcomeLabel = 'L'; }
    return `<div class="replay-card ${outcomeClass}"><div><span style="color:${dirColor};font-weight:700;">${esc(dir)}</span><span style="color:var(--text-primary);margin-left:6px;">${inst}</span><span style="color:var(--text-muted);margin-left:6px;">${setup}</span></div><div style="color:var(--text-muted);font-size:10px;margin-top:2px;">E:${entry} S:${stop} T:${target} R:R ${rr}${timeStr ? ' \u00b7 ' + timeStr : ''}${outcomeLabel ? ' <span style="color:' + outcomeColor + ';">' + outcomeLabel + '</span>' : ''}</div></div>`;
}

// ─── Enrichment Formatting Helpers ────────────────────────────
function formatRVOL(val) {
    const v = parseFloat(val) || 0;
    const cls = v >= 2.0 ? 'enrich-green' : v >= 1.0 ? 'enrich-amber' : 'enrich-dim';
    return `<span class="${cls}">${v.toFixed(1)}x</span>`;
}

function formatCVD(val) {
    const v = parseFloat(val) || 0;
    if (v > 0) return `<span class="enrich-green">▲ Bullish</span>`;
    if (v < 0) return `<span class="enrich-red">▼ Bearish</span>`;
    return `<span class="enrich-dim">— Neutral</span>`;
}

function formatICTConfluence(bull, bear, direction) {
    const val = direction === 'LONG' ? (bull || 0) : (bear || 0);
    const max = 9;
    const cls = val >= 5 ? 'enrich-green' : val >= 3 ? 'enrich-amber' : 'enrich-dim';
    return `<span class="${cls}">${val}/${max}</span>`;
}

function formatKillzone(kz, active) {
    if (!kz || kz === 'NONE') return `<span class="enrich-dim">None</span>`;
    const label = kz.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    return `<span class="${active ? 'enrich-green enrich-highlight' : 'enrich-dim'}">${label}</span>`;
}

function formatZone(zone, pct, direction) {
    const p = Math.round((parseFloat(pct) || 0.5) * 100);
    const aligned = (direction === 'LONG' && zone === 'DISCOUNT') || (direction === 'SHORT' && zone === 'PREMIUM');
    const cls = aligned ? 'enrich-green' : zone === 'NEUTRAL' ? 'enrich-dim' : 'enrich-red';
    const label = zone ? zone.charAt(0) + zone.slice(1).toLowerCase() : 'Neutral';
    return `<span class="${cls}">${label} (${p}%)</span>`;
}

function formatStructure(dir) {
    const d = parseInt(dir) || 0;
    if (d > 0) return `<span class="enrich-green">▲ Uptrend</span>`;
    if (d < 0) return `<span class="enrich-red">▼ Downtrend</span>`;
    return `<span class="enrich-dim">— Undefined</span>`;
}

function renderEnrichmentGrid(instrument, direction) {
    const e = _cachedEnrichment[instrument];
    if (!e) return '';

    const dir = (direction || '').toUpperCase();
    const ictBull = e.ict_confluence_bull || 0;
    const ictBear = e.ict_confluence_bear || 0;
    const fvgBull = e.fvg_confluence_bull || 0;
    const fvgBear = e.fvg_confluence_bear || 0;

    // Volume profile line (POC/VAH/VAL)
    let vpHtml = '';
    if (e.prior_poc) {
        vpHtml = `
            <div class="enrich-item enrich-wide">
                <span class="enrich-label">Levels</span>
                <span class="enrich-value enrich-dim">POC ${formatPrice(e.prior_poc)} | VAH ${formatPrice(e.prior_vah)} | VAL ${formatPrice(e.prior_val)}</span>
            </div>`;
    }

    return `
        <div class="enrichment-grid">
            <div class="enrich-item">
                <span class="enrich-label">RVOL</span>
                <span class="enrich-value">${formatRVOL(e.rvol)}</span>
            </div>
            <div class="enrich-item">
                <span class="enrich-label">CVD</span>
                <span class="enrich-value">${formatCVD(e.cvd)}</span>
            </div>
            <div class="enrich-item">
                <span class="enrich-label">ICT</span>
                <span class="enrich-value">${formatICTConfluence(ictBull, ictBear, dir)}</span>
            </div>
            <div class="enrich-item">
                <span class="enrich-label">Killzone</span>
                <span class="enrich-value">${formatKillzone(e.killzone, e.in_killzone)}</span>
            </div>
            <div class="enrich-item">
                <span class="enrich-label">Zone</span>
                <span class="enrich-value">${formatZone(e.premium_discount, e.premium_discount_pct, dir)}</span>
            </div>
            <div class="enrich-item">
                <span class="enrich-label">FVG</span>
                <span class="enrich-value">${dir === 'LONG' ? fvgBull : fvgBear} scales</span>
            </div>
            <div class="enrich-item">
                <span class="enrich-label">Structure</span>
                <span class="enrich-value">${formatStructure(e.structure_dir_13)}</span>
            </div>
            ${e.volume_climax ? '<div class="enrich-item"><span class="enrich-label">Vol</span><span class="enrich-value enrich-amber">CLIMAX</span></div>' : ''}
            ${vpHtml}
        </div>
    `;
}

// ─── Alert System ──────────────────────────────────────────────
function checkForNewSignals(instruments) {
    if (!instruments) return;
    for (const inst of instruments) {
        const prevState = prevInstrumentStates[inst.instrument];
        const newState = inst.state;
        if (newState === 'TRADE_NOW' && prevState !== 'TRADE_NOW') {
            fireSignalAlert(inst);
        }
        prevInstrumentStates[inst.instrument] = newState;
    }
}

function fireSignalAlert(inst) {
    const headline = (inst.headline || '').toLowerCase();
    const tier = headline.includes('onl') || headline.includes('onh') || headline.includes('overnight') ? 'S' :
                 headline.includes('or high') || headline.includes('opening range') ? 'A' : 'B';

    if (Notification.permission === 'granted') {
        new Notification(`${tier === 'S' ? 'SNIPER' : 'TRADE'}: ${inst.display_name || inst.instrument}`, {
            body: inst.headline,
            requireInteraction: true,
        });
    }

    if (tier !== 'B') {
        playAlertSound(tier);
        setTimeout(() => playAlertSound(tier), 2500);
    }

    // Flash active cards
    setTimeout(() => {
        document.querySelectorAll('.signal-card.trade-now').forEach(c => {
            c.classList.add('signal-flash');
            setTimeout(() => c.classList.remove('signal-flash'), 10000);
        });
    }, 100);
}

function playAlertSound(tier) {
    try {
        const audio = new Audio('/static/alert.wav');
        audio.volume = tier === 'S' ? 0.7 : 0.4;
        audio.play().catch(() => _playToneFallback(tier));
        if (tier === 'S') {
            setTimeout(() => {
                const a2 = new Audio('/static/alert.wav');
                a2.volume = 0.7;
                a2.play().catch(() => {});
            }, 600);
        }
    } catch (e) {
        _playToneFallback(tier);
    }
}

function _playToneFallback(tier) {
    try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const freqs = tier === 'S' ? [523, 659, 523, 659] : [523, 659];
        freqs.forEach((freq, i) => {
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.connect(gain); gain.connect(ctx.destination);
            osc.frequency.value = freq; osc.type = 'sine';
            gain.gain.setValueAtTime(0.3, ctx.currentTime + i * 0.25);
            gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + i * 0.25 + 0.2);
            osc.start(ctx.currentTime + i * 0.25);
            osc.stop(ctx.currentTime + i * 0.25 + 0.2);
        });
    } catch (e) {}
}

async function requestNotificationPermission() {
    if ('Notification' in window && Notification.permission === 'default') {
        await Notification.requestPermission();
    }
}

// ═══════════════════════════════════════════════════════════════
// SIGNALS TAB (Main Dashboard)
// ═══════════════════════════════════════════════════════════════
async function loadSignalsTab() {
    const app = document.getElementById('app');

    // Show skeleton while loading
    app.innerHTML = `
        <div class="layout">
            <div class="col-signals">
                <div class="skeleton-card"></div>
                <div class="skeleton-card"></div>
            </div>
            <div class="col-stats">
                <div class="skeleton-card short"></div>
                <div class="skeleton-card short"></div>
                <div class="skeleton-card short"></div>
            </div>
        </div>
    `;

    try {
        const [instResponse, scorecard, openTrades, recentTrades] = await Promise.all([
            fetchJSON('/api/instruments'),
            fetchJSON('/api/daily-scorecard'),
            fetchJSON('/api/trades/open'),
            fetchJSON('/api/trades/recent?limit=20')
        ]);

        _cachedInstruments = instResponse?.instruments || (Array.isArray(instResponse) ? instResponse : []);
        _cachedBrain = instResponse?.brain || {};
        _cachedEnrichment = instResponse?.enrichment || {};
        _cachedScorecard = scorecard;

        // Update header prices + source labels
        for (const inst of _cachedInstruments) {
            const valEl = document.querySelector(`#hp-${inst.instrument} .hp-value`);
            const srcEl = document.querySelector(`#hp-${inst.instrument} .hp-source`);
            if (valEl && inst.current_price) valEl.textContent = formatPrice(inst.current_price);
            if (srcEl) {
                const { src } = _parsePriceTime(inst.price_time);
                srcEl.textContent = src;
                _priceTimeMeta[inst.instrument] = inst.price_time || '';
            }
        }

        renderSignalsLayout(instResponse, scorecard, openTrades, recentTrades);
    } catch (err) {
        app.innerHTML = '<div class="empty-state">Failed to load data. Retrying...</div>';
    }

    updateLastRefresh();
}

function renderSignalsLayout(instResponse, scorecard, openTrades, recentTrades) {
    const instruments = instResponse?.instruments || (Array.isArray(instResponse) ? instResponse : []);
    const brainDecisions = instResponse?.brain_decisions || [];
    const aiExplanations = instResponse?.ai_explanations || {};
    const brainAnalysis = instResponse?.brain_analysis || {};
    const entryBlocked = instResponse?.entry_blocked || null;
    const sc = scorecard || {};

    // Instruments use detector symbols (ES/NQ/GC); open trades use micro symbols
    // (MES/MNQ/MGC). Normalise both to the detector level before any matching,
    // otherwise a wildcard-sim MNQ position and an NQ trade_plan both render
    // and produce the "same trade, two different entries" bug.
    const MICRO_TO_DET = { MES: 'ES', MNQ: 'NQ', MGC: 'GC' };
    const detOf = (sym) => MICRO_TO_DET[sym] || sym;

    const openByDet = {};
    if (openTrades && openTrades.length > 0) {
        for (const t of openTrades) {
            const k = detOf(t.instrument);
            (openByDet[k] ||= []).push(t);
        }
    }
    const instrumentsWithOpenTrade = new Set(Object.keys(openByDet));

    // Separate instruments by state. An instrument with an open position is
    // IN_TRADE regardless of what the backend classified it as — otherwise the
    // brain's latest scan of the same symbol shows up as a competing TRADE_NOW
    // card with different (re-computed) entry/stop/target.
    const tradeNow = instruments.filter(i => i.state === 'TRADE_NOW' && !instrumentsWithOpenTrade.has(i.instrument));
    const inTradeRaw = instruments.filter(i => i.state === 'IN_TRADE');
    const inTradeExtra = instruments.filter(
        i => i.state !== 'IN_TRADE' && instrumentsWithOpenTrade.has(i.instrument)
    );
    const inTrade = [...inTradeRaw, ...inTradeExtra];
    const settingUp = instruments.filter(i => i.state === 'SETTING_UP' && !instrumentsWithOpenTrade.has(i.instrument));
    const watching = instruments.filter(
        i => (i.state === 'WATCHING' || i.state === 'DONE') && !instrumentsWithOpenTrade.has(i.instrument)
    );

    // Build active signal cards (trade now + in trade)
    let signalCardsHtml = '';

    // Recent signals bar (persisted alerts from analytics DB)
    signalCardsHtml += renderRecentSignalsBar();

    // Staleness banner: warn if signal engine hasn't written states in > 5 min
    // But not during market close (5:00-5:59 PM ET daily) — daemon restarts at ETH open
    const generatedAt = instResponse?.generated_at;
    if (generatedAt) {
        const ageMs = Date.now() - new Date(generatedAt).getTime();
        const nowET = new Date().toLocaleString('en-US', {timeZone: 'America/New_York'});
        const etHour = new Date(nowET).getHours();
        const isMarketClosed = (etHour === 17); // 5pm ET = daily close
        if (ageMs > 5 * 60 * 1000 && !isMarketClosed) {
            const ageMins = Math.round(ageMs / 60000);
            const ageHrs = Math.floor(ageMins / 60);
            const ageStr = ageHrs > 0 ? `${ageHrs}h ${ageMins % 60}m` : `${ageMins}m`;
            signalCardsHtml += `
                <div class="stale-banner">
                    ⚠ Signal engine last ran ${ageStr} ago — signals may be outdated. Prices are still live.
                </div>
            `;
        } else if (ageMs > 5 * 60 * 1000 && isMarketClosed) {
            signalCardsHtml += `
                <div class="stale-banner" style="background:var(--surface,#1e1e2e);border-color:#444">
                    Market closed (5:00 PM ET). Engine restarts at ETH open (6:00 PM ET).
                </div>
            `;
        }
    }

    // Eval mode banner (persistent, non-dismissible)
    const evalCfg = instResponse?.eval_config || _cachedEvalConfig;
    if (evalCfg && evalCfg.enabled) {
        const cap = evalCfg.daily_loss_cap || 500;
        const strats = (evalCfg.strategies || []).length;
        const combos = evalCfg.combo_count || 0;
        const ruin = evalCfg.ruin_probability ?? '?';
        const bannerText = evalCfg.banner || `EVAL MODE: ${strats} strategies | ${combos} combos | $${cap} daily cap | ${ruin}% ruin`;
        signalCardsHtml += `
            <div class="eval-banner">
                <span class="eval-banner-icon">&#x1F6E1;</span>
                <span class="eval-banner-text">${bannerText}</span>
            </div>
        `;
    }

    // Info banner (dismissible)
    if (!localStorage.getItem('lucid_banner_dismissed')) {
        signalCardsHtml += `
            <div class="info-banner" id="info-banner">
                <span class="info-banner-text">
                    Take every signal. Small losses are the plan. 2 winners cover 5 losers. Trust the math.
                </span>
                <button class="info-banner-dismiss" onclick="document.getElementById('info-banner').remove(); localStorage.setItem('lucid_banner_dismissed','1');">&times;</button>
            </div>
        `;
    }

    // Market Context Panel (collapsible)
    signalCardsHtml += renderMarketContextPanel();

    // TRADE NOW cards
    for (const inst of tradeNow) {
        signalCardsHtml += renderTradeNowCard(inst, aiExplanations, brainAnalysis, generatedAt, entryBlocked);
    }

    // Blocked signals (conflict detection)
    const blockedDecisions = brainDecisions.filter(d => d.hard_blocked === true);
    if (blockedDecisions.length > 0) {
        for (const d of blockedDecisions) {
            const inst2 = d.instrument || '';
            const dir2 = (d.direction || '').toUpperCase();
            const setup2 = (d.setup || d.signal_mode || '').replace(/_/g, ' ');
            const reason2 = d.hard_block_reason || d.block_reason || 'Blocked by brain';
            signalCardsHtml += `
                <div class="signal-card blocked-signal">
                    <div class="blocked-badge">BLOCKED</div>
                    <div class="blocked-info">
                        ${esc(inst2)} ${esc(dir2)} — ${esc(setup2)}
                        <span class="blocked-reason">${esc(reason2)}</span>
                    </div>
                </div>
            `;
        }
    }

    // IN_TRADE cards (live positions). Match by detector symbol so the
    // wildcard SIM_EVAL's MNQ position lands under the NQ instrument card.
    const renderedDets = new Set();
    for (const inst of inTrade) {
        const positions = openByDet[inst.instrument] || [];
        signalCardsHtml += renderLiveTradeCard(inst, positions, aiExplanations);
        renderedDets.add(inst.instrument);
    }

    // Truly orphaned open trades (no instrument state at all — rare). Render
    // each only once using the detector key so we never produce a second
    // card for a trade we already showed above.
    for (const [det, trades] of Object.entries(openByDet)) {
        if (renderedDets.has(det)) continue;
        for (const t of trades) {
            signalCardsHtml += renderOpenTradeCard(t);
        }
    }

    // SETTING_UP cards
    for (const inst of settingUp) {
        signalCardsHtml += renderSettingUpCard(inst, brainAnalysis);
    }

    // WATCHING cards (collapsed)
    if (watching.length > 0) {
        signalCardsHtml += `<div class="section-label mt-12">Watching</div>`;
        for (const inst of watching) {
            signalCardsHtml += renderWatchingCard(inst, brainAnalysis);
        }
    }

    // If no active signals at all
    if (tradeNow.length === 0 && inTrade.length === 0 && (!openTrades || openTrades.length === 0) && settingUp.length === 0) {
        signalCardsHtml += `
            <div class="signal-card" style="text-align:center; padding: 40px 20px;">
                <div style="font-size: 14px; color: var(--text-muted); margin-bottom: 8px;">No active signals right now</div>
                <div style="font-size: 12px; color: var(--text-muted);">Scanning markets for setups...</div>
            </div>
        `;
    }

    // CLOSED TODAY section — filter to only today's trades by exit_time
    if (recentTrades && recentTrades.length > 0) {
        const todayStr = new Date().toISOString().slice(0, 10);
        const todayTrades = recentTrades.filter(t => {
            const et = t.exit_time || '';
            return et.slice(0, 10) === todayStr || et.includes(todayStr);
        });
        const olderTrades = recentTrades.filter(t => {
            const et = t.exit_time || '';
            return et.slice(0, 10) !== todayStr && !et.includes(todayStr);
        });
        if (todayTrades.length > 0) {
            signalCardsHtml += `<div class="section-label mt-24">Closed Today</div>`;
            for (const t of todayTrades.slice(0, 10)) {
                signalCardsHtml += renderClosedTradeCard(t);
            }
        }
        if (olderTrades.length > 0) {
            signalCardsHtml += `<div class="section-label mt-24">Recent Trades</div>`;
            for (const t of olderTrades.slice(0, 5)) {
                signalCardsHtml += renderClosedTradeCard(t);
            }
        }
    }

    // Last 24h replay section
    signalCardsHtml += `
        <div class="section-label mt-24" style="display:flex;align-items:center;">
            Last 24h
            <button class="replay-toggle" onclick="toggleReplaySection(this)">Last 24h</button>
        </div>
        <div id="replay-section" style="display:none;"></div>
    `;

    // Build stats sidebar
    const statsHtml = buildStatsSidebar(sc, recentTrades);

    document.getElementById('app').innerHTML = `
        <div class="layout">
            <div class="col-signals">${signalCardsHtml}</div>
            <div class="col-stats" id="stats-sidebar">${statsHtml}</div>
        </div>
    `;
}

function renderSignalsTab(instResponse) {
    // Quick re-render from polling — only if we have existing layout
    const sidebar = document.getElementById('stats-sidebar');
    if (!sidebar) return;

    // Full re-render is handled by loadSignalsTab on tab switch
    // Polling just updates prices + sidebar
}

// ─── Market Context Panel ──────────────────────────────────────

function renderMarketContextPanel() {
    const mc = _cachedMarketContext;
    if (!mc) return '';

    const collapsed = window.innerWidth < 768 ? 'collapsed' : '';
    const garchLabel = (mc.garch_regime || 'NORMAL').replace(/_/g, ' ');
    const garchMult = mc.garch_size_mult != null ? `${mc.garch_size_mult}x size` : '';
    const hmmState = mc.hmm_state || 'Unknown';
    const hmmBias = mc.hmm_bias || '';
    const session = (mc.session || '').replace(/_/g, ' ') || '--';
    const kz = mc.killzone || 'NONE';
    const kzActive = mc.in_killzone;
    const kzLabel = kz === 'NONE' ? 'No killzone' : kz.replace(/_/g, ' ');
    const kzClass = kzActive ? 'enrich-green enrich-highlight' : 'enrich-dim';

    // Events
    let eventsHtml = '';
    const events = mc.upcoming_events || [];
    if (events.length > 0) {
        eventsHtml = events.slice(0, 4).map(e => {
            const etype = (e.event_type || '').toUpperCase();
            const expected = e.expected_value ? ` (expected ${e.expected_value})` : '';
            return `<div class="mc-event">&#x2022; ${etype} — ${e.date}${expected}</div>`;
        }).join('');
    } else {
        eventsHtml = '<div class="mc-event enrich-dim">No high-impact events this week</div>';
    }

    // Golden combos
    let combosHtml = '';
    const golden = mc.golden_combos || [];
    if (golden.length > 0) {
        combosHtml = golden.map(g => {
            const parts = g.combo.split('|');
            const label = parts.join(' + ');
            return `<div class="mc-combo">&#x2022; ${label} = ${Math.round(g.wr * 100)}% WR (PF ${g.pf.toFixed(1)})</div>`;
        }).join('');
    }
    const deathActive = (mc.death_combos || []).length > 0;
    const deathHtml = deathActive
        ? `<div class="mc-combo enrich-red">&#x2022; Death combo active — check before trading</div>`
        : `<div class="mc-combo enrich-dim">&#x2022; No death combos active</div>`;

    // Today's stats
    const fired = mc.today_signals_fired || 0;
    const pnl = mc.today_pnl || 0;
    const wins = mc.today_wins || 0;
    const losses = mc.today_losses || 0;
    const pnlClass = pnl >= 0 ? 'enrich-green' : 'enrich-red';
    const pnlStr = pnl >= 0 ? `+$${pnl.toFixed(0)}` : `-$${Math.abs(pnl).toFixed(0)}`;

    // Payout
    const payDays = mc.payout_profitable_days || 0;
    const payTarget = mc.payout_target_days || 5;

    return `
        <div class="market-context-panel ${collapsed}" id="market-context-panel">
            <div class="mc-header" onclick="document.getElementById('market-context-panel').classList.toggle('collapsed')">
                <span class="mc-title">MARKET CONTEXT</span>
                <span class="mc-toggle">&#x25BC;</span>
            </div>
            <div class="mc-body">
                <div class="mc-grid">
                    <div class="mc-section">
                        <div class="mc-row"><span class="mc-label">GARCH Regime</span><span class="mc-value">${garchLabel} (${garchMult})</span></div>
                        <div class="mc-row"><span class="mc-label">HMM State</span><span class="mc-value">${hmmState}${hmmBias ? ' (' + hmmBias + ')' : ''}</span></div>
                        <div class="mc-row"><span class="mc-label">Session</span><span class="mc-value">${session}</span></div>
                        <div class="mc-row"><span class="mc-label">Killzone</span><span class="mc-value ${kzClass}">${kzLabel}${kzActive ? ' &#x25CF;' : ''}</span></div>
                    </div>
                    <div class="mc-section">
                        <div class="mc-subsection-title">Next Events</div>
                        ${eventsHtml}
                    </div>
                    <div class="mc-section">
                        <div class="mc-subsection-title">Brain Memory</div>
                        ${combosHtml}
                        ${deathHtml}
                    </div>
                    <div class="mc-section">
                        <div class="mc-subsection-title">Today</div>
                        <div class="mc-row"><span class="mc-label">Signals</span><span class="mc-value">${fired} fired (${wins}W / ${losses}L)</span></div>
                        <div class="mc-row"><span class="mc-label">Paper P&L</span><span class="mc-value ${pnlClass}">${pnlStr}</span></div>
                        <div class="mc-row"><span class="mc-label">Payout</span><span class="mc-value">Day ${payDays} of ${payTarget} profitable</span></div>
                    </div>
                </div>
            </div>
        </div>
    `;
}

// ─── Signal Card Renderers ─────────────────────────────────────

function renderTradeNowCard(inst, aiExplanations, brainAnalysis, generatedAt, entryBlocked) {
    const tp = inst.trade_plan || {};
    const dir = (tp.direction || '').toUpperCase();
    const dirClass = dir === 'LONG' ? 'long' : 'short';
    const actionWord = dir === 'LONG' ? 'BUY' : 'SELL';
    const headline = inst.headline || inst.context_summary || '';
    const displayName = inst.name || inst.display_name || inst.instrument;
    const isBlocked = !!entryBlocked;

    // TP levels from brain decision
    const tp1 = tp.tp1_price;
    const tp2 = tp.tp2_price;
    const tp3 = tp.tp3_price;
    // riskDist must be declared here (outer scope) so ddImpactHtml block below can use it
    const riskDist = tp.entry_price && tp.stop_price ? Math.abs(tp.entry_price - tp.stop_price) : 0;
    let tpHtml = '';
    if (tp1 || tp2 || tp3) {
        const tpParts = [];
        if (tp1) {
            const r1 = riskDist > 0 ? (Math.abs(tp1 - tp.entry_price) / riskDist).toFixed(1) : '?';
            tpParts.push(`TP1: ${formatPrice(tp1)} (${r1}R)`);
        }
        if (tp2) {
            const r2 = riskDist > 0 ? (Math.abs(tp2 - tp.entry_price) / riskDist).toFixed(1) : '?';
            tpParts.push(`TP2: ${formatPrice(tp2)} (${r2}R)`);
        }
        if (tp3) {
            const r3 = riskDist > 0 ? (Math.abs(tp3 - tp.entry_price) / riskDist).toFixed(1) : '?';
            tpParts.push(`TP3: ${formatPrice(tp3)} (${r3}R)`);
        }
        tpHtml = `<div class="tp-levels">${tpParts.join(' | ')}</div>`;
    }

    // Entry zone badge
    const ez = tp.entry_zone;
    let ezHtml = '';
    if (ez) {
        const ezStatus = (ez.status || '').toUpperCase();
        const ezClass = ezStatus === 'GOOD' ? 'ez-good' : ezStatus === 'LATE' ? 'ez-late' : 'ez-missed';
        const liveRr = ez.live_rr != null ? ` | Live R:R: ${parseFloat(ez.live_rr).toFixed(1)}x` : '';
        const distR = ez.distance_r != null ? ` | Dist: ${parseFloat(ez.distance_r).toFixed(1)}R` : '';
        ezHtml = `<span class="ez-badge ${ezClass}">${esc(ezStatus)}${liveRr}${distR}</span>`;
    }

    // Potential drawdown impact if this trade stops out
    let ddImpactHtml = '';
    if (typeof _cachedDrawdown !== 'undefined' && _cachedDrawdown && riskDist > 0) {
        const currentPnl = _cachedDrawdown.combined_pnl || 0;
        const stopLoss = riskDist * (inst.point_value || 5);
        const potentialPnl = currentPnl - stopLoss;
        const impactClass = potentialPnl <= -2000 ? 'red' : potentialPnl <= -1500 ? 'yellow' : '';
        const label = potentialPnl <= -2000 ? 'WOULD BLOW' : potentialPnl <= -1500 ? 'WARNING ZONE' : '';
        if (label) {
            ddImpactHtml = `<div class="dd-impact ${impactClass}">If stopped: ${formatCurrency(potentialPnl)} ${label}</div>`;
        }
    }

    const steps = tp.copy_steps || [
        `Open your broker and find ${inst.instrument}`,
        `Click ${actionWord}`,
        `Set stop loss: ${formatPrice(tp.stop_price)}`,
        `Set take profit: ${formatPrice(tp.target_price)}`,
        `Walk away — let the trade play out`,
    ];

    // Signal staleness
    let _signalAgeClass = '';
    let _signalAgeBadge = '';
    if (generatedAt) {
        const ageMs = Date.now() - new Date(generatedAt).getTime();
        const ageMins = Math.round(ageMs / 60000);
        if (ageMs >= 15 * 60 * 1000) {
            _signalAgeClass = ' signal-stale';
            _signalAgeBadge = `<span class="stale-badge">STALE</span><span class="signal-age">${ageMins}m ago</span>`;
        } else if (ageMs >= 5 * 60 * 1000) {
            _signalAgeClass = ' signal-aging';
            _signalAgeBadge = `<span class="signal-age">${ageMins}m ago</span>`;
        } else if (ageMins >= 1) {
            _signalAgeBadge = `<span class="signal-age">${ageMins}m ago</span>`;
        }
    }

    const cardClass = isBlocked ? 'signal-card signal-only' : `signal-card trade-now signal-flash${_signalAgeClass}`;
    const badgeClass = isBlocked ? 'card-status signal-only-status' : 'card-status trade-now-status';
    const badgeLabel = isBlocked ? 'SIGNAL ONLY' : 'TRADE NOW';
    const dotHtml = isBlocked ? '' : '<span class="live-dot"></span>';
    const blockBanner = isBlocked
        ? `<div class="block-reason-banner">${esc(entryBlocked)}</div>`
        : '';

    return `
        <div class="${cardClass}">
            <div class="card-header">
                <div class="${badgeClass}">
                    ${dotHtml}
                    ${badgeLabel}
                </div>
                <span class="card-time">${formatTimeShort(new Date())}</span>${_signalAgeBadge}
            </div>

            ${blockBanner}

            <div class="card-main">
                <div class="instrument-row">
                    <span class="direction ${dirClass}">${dir}</span>
                    <span class="instrument">${esc(displayName)}</span>
                    ${ezHtml}
                </div>
            </div>

            ${headline ? `<div class="card-headline">${formatRichText(headline)}</div>` : ''}

            <div class="price-grid">
                <div class="price-item">
                    <span class="label">Entry</span>
                    <span class="value">${formatPrice(tp.entry_price)}</span>
                </div>
                <div class="price-item stop">
                    <span class="label">Stop</span>
                    <span class="value">${formatPrice(tp.stop_price)}</span>
                </div>
                <div class="price-item target">
                    <span class="label">Target</span>
                    <span class="value">${formatPrice(tp.target_price)}</span>
                </div>
                <div class="price-item">
                    <span class="label">R:R</span>
                    <span class="value">${formatRR(tp.risk_reward)}</span>
                </div>
            </div>

            ${tp.win_rate ? `<div class="ev-line">${formatEV(tp.win_rate, tp.risk_reward)}</div>` : ''}
            ${renderEnrichmentGrid(inst.instrument, dir)}
            ${tpHtml}
            ${ddImpactHtml}

            <button class="copy-steps-toggle" onclick="this.nextElementSibling.classList.toggle('visible')">
                How to copy this trade
            </button>
            <div class="copy-steps">
                ${steps.map((s, i) => `<div class="copy-step"><span class="step-num">${i + 1}</span> ${esc(s)}</div>`).join('')}
            </div>

            <button class="ai-toggle"
                data-instrument="${esc(inst.instrument)}"
                data-direction="${esc(dir)}"
                data-entry="${tp.entry_price || ''}"
                data-stop="${tp.stop_price || ''}"
                data-target="${tp.target_price || ''}"
                data-strategy="${esc(tp.strategy || inst.headline || '')}"
                data-rr="${tp.risk_reward || ''}"
                onclick="handleAiToggle(this)">
                Why This Trade?
            </button>
            <div class="ai-panel hidden"></div>
        </div>
    `;
}

function renderLiveTradeCard(inst, positions, aiExplanations) {
    const pos = inst.position || positions[0] || {};
    const dir = (pos.direction || '').toUpperCase();
    const dirClass = dir === 'LONG' ? 'long' : 'short';
    const upnl = pos.upnl || 0;
    const pnlClass = upnl >= 0 ? 'profit' : 'loss';
    const displayName = inst.name || inst.display_name || inst.instrument;

    // Progress calculation
    let progressPct = 50;
    let progressClass = 'neutral';
    if (pos.entry_price && pos.current_price && pos.target_price && pos.stop_price) {
        const totalRange = Math.abs(pos.target_price - pos.stop_price);
        if (totalRange > 0) {
            if (dir === 'LONG') {
                progressPct = Math.max(0, Math.min(100, ((pos.current_price - pos.stop_price) / totalRange) * 100));
            } else {
                progressPct = Math.max(0, Math.min(100, ((pos.stop_price - pos.current_price) / totalRange) * 100));
            }
        }
        progressClass = upnl >= 0 ? 'profit' : 'loss';
    }

    const ptsMove = pos.entry_price && pos.current_price
        ? ((dir === 'LONG' ? 1 : -1) * (pos.current_price - pos.entry_price)).toFixed(2)
        : '0.00';

    const statusText = upnl >= 0 ? 'Price moving toward target' : 'Price moving toward stop — HOLD';

    // TP indicators
    const tp1Hit = pos.tp1_hit;
    const tp2Hit = pos.tp2_hit;
    const tp1Price = pos.tp1_price;
    const tp2Price = pos.tp2_price;
    const tp3Price = pos.tp3_price;
    let tpIndicatorHtml = '';
    if (tp1Price || tp2Price || tp3Price) {
        const tp1Label = tp1Hit ? 'TP1 &#10003;' : `TP1 ${tp1Price ? formatPrice(tp1Price) : ''}`;
        const tp2Label = tp2Hit ? 'TP2 &#10003;' : `TP2 ${tp2Price ? formatPrice(tp2Price) : ''}`;
        const tp3Label = tp3Price ? `TP3 ${formatPrice(tp3Price)}` : '';
        const parts = [
            `<span class="${tp1Hit ? 'tp-hit' : 'tp-pending'}">${tp1Label}</span>`,
            `<span class="${tp2Hit ? 'tp-hit' : 'tp-pending'}">${tp2Label}</span>`,
            tp3Label ? `<span class="tp-pending">${tp3Label}</span>` : '',
        ].filter(Boolean);
        tpIndicatorHtml = `<div class="tp-indicators">${parts.join(' | ')}</div>`;
    }

    // Breakeven stop badge + effective stop
    const isBE = pos.breakeven_stop === true;
    const effectiveStop = pos.effective_stop != null ? pos.effective_stop : pos.stop_price;
    const stopLabel = isBE ? 'Stop (BE)' : 'Stop';
    const beBadge = isBE ? `<span class="be-badge">Stop → BE</span>` : '';

    return `
        <div class="signal-card active ${pnlClass}">
            <div class="card-header">
                <div class="card-status live">
                    <span class="live-dot"></span>
                    LIVE
                </div>
                <span class="card-time">${esc(pos.hold_duration || '')}</span>
            </div>

            <div class="card-main">
                <div class="instrument-row">
                    <span class="direction ${dirClass}">${dir}</span>
                    <span class="instrument">${esc(displayName)}</span>
                    ${beBadge}
                </div>
                <div class="pnl">
                    <span class="pnl-dollars ${pnlClass}">${formatCurrency(upnl)}</span>
                    <span class="pnl-points">${ptsMove > 0 ? '+' : ''}${ptsMove} pts</span>
                </div>
            </div>

            <div class="price-grid">
                <div class="price-item">
                    <span class="label">Entry</span>
                    <span class="value">${formatPrice(pos.entry_price)}</span>
                </div>
                <div class="price-item stop">
                    <span class="label">${stopLabel}</span>
                    <span class="value">${formatPrice(effectiveStop)}</span>
                </div>
                <div class="price-item target">
                    <span class="label">Target</span>
                    <span class="value">${formatPrice(pos.target_price)}</span>
                </div>
                <div class="price-item">
                    <span class="label">R:R</span>
                    <span class="value">${formatRR(pos.risk_reward || inst.trade_plan?.risk_reward)}</span>
                </div>
            </div>

            ${tpIndicatorHtml}

            <div class="progress-bar">
                <div class="progress-fill ${progressClass}" style="width: ${progressPct.toFixed(0)}%"></div>
            </div>
            <span class="progress-label">${statusText}</span>

            <button class="ai-toggle"
                data-instrument="${esc(inst.instrument)}"
                data-direction="${esc(dir)}"
                data-entry="${pos.entry_price || ''}"
                data-stop="${pos.stop_price || ''}"
                data-target="${pos.target_price || ''}"
                data-strategy="${esc(pos.signal_mode || '')}"
                data-rr="${pos.risk_reward || ''}"
                onclick="handleAiToggle(this)">
                Why This Trade?
            </button>
            <div class="ai-panel hidden"></div>
        </div>
    `;
}

function renderOpenTradeCard(trade) {
    const dir = (trade.direction || '').toUpperCase();
    const dirClass = dir === 'LONG' ? 'long' : 'short';
    const upnl = trade.upnl || 0;
    const pnlClass = upnl >= 0 ? 'profit' : 'loss';

    // TP indicators
    const tp1Hit = trade.tp1_hit;
    const tp2Hit = trade.tp2_hit;
    const tp1Price = trade.tp1_price;
    const tp2Price = trade.tp2_price;
    const tp3Price = trade.tp3_price;
    let tpIndicatorHtml = '';
    if (tp1Price || tp2Price || tp3Price) {
        const parts = [
            tp1Price ? `<span class="${tp1Hit ? 'tp-hit' : 'tp-pending'}">${tp1Hit ? 'TP1 &#10003;' : 'TP1 ' + formatPrice(tp1Price)}</span>` : '',
            tp2Price ? `<span class="${tp2Hit ? 'tp-hit' : 'tp-pending'}">${tp2Hit ? 'TP2 &#10003;' : 'TP2 ' + formatPrice(tp2Price)}</span>` : '',
            tp3Price ? `<span class="tp-pending">TP3 ${formatPrice(tp3Price)}</span>` : '',
        ].filter(Boolean);
        tpIndicatorHtml = `<div class="tp-indicators">${parts.join(' | ')}</div>`;
    }

    // Breakeven stop
    const isBE = trade.breakeven_stop === true;
    const effectiveStop = trade.effective_stop != null ? trade.effective_stop : trade.stop_price;
    const stopLabel = isBE ? 'Stop (BE)' : 'Stop';
    const beBadge = isBE ? `<span class="be-badge">Stop → BE</span>` : '';

    return `
        <div class="signal-card active ${pnlClass}">
            <div class="card-header">
                <div class="card-status live">
                    <span class="live-dot"></span>
                    LIVE
                </div>
                <span class="card-time">${esc(trade.hold_duration || '')}</span>
            </div>
            <div class="card-main">
                <div class="instrument-row">
                    <span class="direction ${dirClass}">${dir}</span>
                    <span class="instrument">${esc(trade.instrument)}</span>
                    ${beBadge}
                </div>
                <div class="pnl">
                    <span class="pnl-dollars ${pnlClass}">${formatCurrency(upnl)}</span>
                </div>
            </div>
            <div class="price-grid">
                <div class="price-item">
                    <span class="label">Entry</span>
                    <span class="value">${formatPrice(trade.entry_price)}</span>
                </div>
                <div class="price-item stop">
                    <span class="label">${stopLabel}</span>
                    <span class="value">${formatPrice(effectiveStop)}</span>
                </div>
                <div class="price-item target">
                    <span class="label">Target</span>
                    <span class="value">${formatPrice(trade.target_price)}</span>
                </div>
                <div class="price-item">
                    <span class="label">R:R</span>
                    <span class="value">${formatRR(trade.risk_reward)}</span>
                </div>
            </div>
            ${tpIndicatorHtml}
        </div>
    `;
}

function renderSettingUpCard(inst, brainAnalysis) {
    const f = inst.forming_setup || inst.trade_plan || {};
    const dir = (f.direction || '').toUpperCase();
    const dirClass = dir === 'LONG' ? 'long' : 'short';
    const headline = inst.headline || inst.context_summary || '';

    return `
        <div class="signal-card setting-up">
            <div class="card-header">
                <div class="card-status setting-up-status">SETTING UP</div>
                <span class="card-time">${formatTimeShort(new Date())}</span>
            </div>
            <div class="card-main">
                <div class="instrument-row">
                    ${dir ? `<span class="direction ${dirClass}">${dir}</span>` : ''}
                    <span class="instrument">${esc(inst.instrument)}</span>
                </div>
            </div>
            ${headline ? `<div class="card-headline">${formatRichText(headline)}</div>` : ''}
            ${f.entry_price ? `
                <div class="price-grid">
                    <div class="price-item">
                        <span class="label">Entry</span>
                        <span class="value">~${formatPrice(f.entry_price)}</span>
                    </div>
                    <div class="price-item stop">
                        <span class="label">Stop</span>
                        <span class="value">${formatPrice(f.stop_price)}</span>
                    </div>
                    <div class="price-item target">
                        <span class="label">Target</span>
                        <span class="value">${formatPrice(f.target_price)}</span>
                    </div>
                    <div class="price-item">
                        <span class="label">R:R</span>
                        <span class="value">${formatRR(f.risk_reward)}</span>
                    </div>
                </div>
            ` : ''}
        </div>
    `;
}

function renderWatchingCard(inst, brainAnalysis) {
    const ba = (brainAnalysis || {})[inst.instrument];
    const narrative = ba?.narrative || '';
    const headline = inst.headline || inst.context_summary || '';

    return `
        <div class="signal-card watching">
            <div class="card-header">
                <div class="card-status watching-status">WATCHING</div>
            </div>
            <div class="card-main">
                <div class="instrument-row">
                    <span class="instrument" style="font-size:16px">${esc(inst.name || inst.display_name || inst.instrument)}</span>
                </div>
                <span style="font-family:var(--font-mono);font-size:14px;color:var(--text-secondary)">${formatPrice(inst.current_price)}</span>
            </div>
            ${headline ? `<div class="card-headline" style="font-size:12px">${formatRichText(headline)}</div>` : ''}
            ${narrative ? (() => {
                const firstPeriod = narrative.indexOf('.');
                const short = firstPeriod > 0 ? narrative.slice(0, firstPeriod + 1) : narrative;
                const hasTail = firstPeriod > 0 && narrative.length > firstPeriod + 2;
                const uid = 'nar-' + Math.random().toString(36).slice(2, 8);
                return `<div class="narrative-wrap" id="${uid}" style="font-size:11px;color:var(--text-muted);margin-top:4px">
                    <span class="narrative-short">${esc(short)}</span>
                    ${hasTail ? `<span class="narrative-full">${esc(narrative)}</span>` : ''}
                    ${hasTail ? `<span class="narrative-toggle" onclick="document.getElementById('${uid}').classList.toggle('narrative-expanded')"> more</span>` : ''}
                </div>`;
            })() : ''}
        </div>
    `;
}

function renderClosedTradeCard(trade) {
    const dir = (trade.direction || '').toUpperCase();
    const dirClass = dir === 'LONG' ? 'long' : 'short';
    const pnl = trade.realized_pnl_dollars || trade.pnl || 0;
    const isWin = pnl >= 0;
    const exitReason = trade.exit_reason || '';
    const duration = computeDuration(trade.entry_time, trade.exit_time);

    return `
        <div class="signal-card closed ${isWin ? 'win' : 'loss-card'} trade-card-compact">
            <div class="trade-card-top">
                <div class="trade-card-left">
                    <span class="card-status ${isWin ? 'win-status' : 'loss-status'}">${isWin ? 'WIN' : 'LOSS'}</span>
                    <span class="direction ${dirClass}" style="margin-left:6px">${dir}</span>
                    <span class="instrument" style="font-size:14px;margin-left:4px">${esc(trade.instrument)}</span>
                    <span class="card-time" style="margin-left:8px">${trade.exit_time ? trade.exit_time.slice(5,10) + ' ' : ''}${formatTimeRange(trade.entry_time, trade.exit_time)}</span>
                </div>
                <span class="pnl-dollars ${isWin ? 'profit' : 'loss'}" style="font-size:16px;font-family:var(--font-mono);font-weight:700">${formatCurrency(pnl)}</span>
            </div>
            <div class="trade-card-detail">
                <span class="trade-detail-item"><span class="label">ENTRY</span> <span class="value">${formatPrice(trade.entry_price)}</span></span>
                <span class="trade-detail-sep">/</span>
                <span class="trade-detail-item"><span class="label">EXIT</span> <span class="value">${formatPrice(trade.exit_price)}</span></span>
                <span class="trade-detail-sep">/</span>
                <span class="trade-detail-item"><span class="label">DUR</span> <span class="value" style="color:var(--text-secondary)">${duration}</span></span>
                ${exitReason ? `<span class="trade-detail-sep">/</span><span class="trade-detail-item" style="color:var(--text-muted)">${esc(exitReason)}</span>` : ''}
            </div>
        </div>
    `;
}

// ─── Stats Sidebar ─────────────────────────────────────────────

function buildStatsSidebar(sc, recentTrades) {
    const netPnl = (sc.net_pnl || 0) + (sc.open_upnl || 0);
    const trades = sc.trades_today || 0;
    const wins = sc.wins || 0;
    const losses = sc.losses || 0;
    const winRate = trades > 0 ? Math.round((wins / trades) * 100) : 0;
    const bestPnl = sc.best_trade?.pnl || 0;
    const profDays = sc.profitable_days_cycle || 0;
    const payoutTarget = sc.payout_target_days || 5;
    const drawdownRemaining = sc.drawdown_remaining != null ? sc.drawdown_remaining : MAX_DRAWDOWN;
    const drawdownUsed = MAX_DRAWDOWN - drawdownRemaining;
    const drawdownPct = Math.min(100, (drawdownUsed / MAX_DRAWDOWN) * 100);
    const ddStatus = drawdownPct < 50 ? 'safe' : drawdownPct < 75 ? 'warning' : 'danger';

    // Instrument breakdown from recent trades
    const instBreakdown = {};
    if (recentTrades) {
        for (const t of recentTrades) {
            const sym = t.instrument || 'Unknown';
            if (!instBreakdown[sym]) instBreakdown[sym] = { pnl: 0, trades: 0 };
            instBreakdown[sym].pnl += (t.realized_pnl_dollars || t.pnl || 0);
            instBreakdown[sym].trades++;
        }
    }

    let html = '';

    // Today's Performance
    html += `
        <div class="stats-card">
            <div class="stats-card-title">Today's Performance</div>
            <div class="perf-grid">
                <div class="perf-item">
                    <span class="perf-label">Net P&L</span>
                    <span class="perf-value ${netPnl >= 0 ? 'profit' : 'loss'}">${formatCurrency(netPnl)}</span>
                </div>
                <div class="perf-item">
                    <span class="perf-label">Trades</span>
                    <span class="perf-value sm">${trades}</span>
                </div>
                <div class="perf-item">
                    <span class="perf-label">Win Rate</span>
                    <span class="perf-value sm">${winRate}%</span>
                </div>
                <div class="perf-item">
                    <span class="perf-label">Best</span>
                    <span class="perf-value sm ${bestPnl >= 0 ? 'profit' : 'loss'}">${formatCurrency(bestPnl)}</span>
                </div>
            </div>
        </div>
    `;

    // Payout Progress — placeholder, filled by _renderPayoutCard
    html += `<div class="stats-card" id="payout-card">${_renderPayoutCardInner(profDays, payoutTarget)}</div>`;


    // Drawdown
    html += `
        <div class="stats-card">
            <div class="stats-card-title">Drawdown</div>
            <div class="drawdown-outer">
                <div class="drawdown-fill ${ddStatus}" style="width: ${drawdownPct.toFixed(0)}%"></div>
            </div>
            <div class="drawdown-label-row">
                <span class="drawdown-label-text">${drawdownPct.toFixed(0)}% used</span>
                <span class="drawdown-label-text">$${drawdownRemaining.toFixed(0)} remaining</span>
            </div>
        </div>
    `;

    // Instrument Breakdown
    const instEntries = Object.entries(instBreakdown);
    if (instEntries.length > 0) {
        html += `
            <div class="stats-card">
                <div class="stats-card-title">Instrument Breakdown</div>
                ${instEntries.sort((a, b) => b[1].pnl - a[1].pnl).map(([sym, data]) => `
                    <div class="breakdown-row">
                        <span class="breakdown-inst">${esc(sym)}</span>
                        <span class="breakdown-pnl ${data.pnl >= 0 ? 'profit' : 'loss'}">${formatCurrency(data.pnl)}</span>
                        <span class="breakdown-trades">${data.trades}t</span>
                    </div>
                `).join('')}
            </div>
        `;
    }

    return html;
}

function _renderPayoutCardInner(fallbackProfDays, fallbackTarget) {
    const payout = _cachedPayout;
    const pProfDays = payout ? payout.profitable_days : fallbackProfDays;
    const pTarget = payout ? payout.profitable_days_needed : fallbackTarget;
    const pCyclePnl = payout ? payout.cycle_pnl : 0;
    const pEligible = payout ? payout.eligible : false;
    const pSplitLabel = payout ? (payout.split_label || '100%') : '100%';
    const pDaysLeft = payout ? payout.days_until_eligible : (fallbackTarget - fallbackProfDays);
    const pCycleNum = payout ? payout.cycle_number : 1;
    const pDayWR = payout?.all_time?.day_win_rate || 0;

    return `
        <div class="stats-card-title">Payout Progress ${pEligible ? '<span style="color:var(--green);font-weight:700;margin-left:6px">ELIGIBLE</span>' : ''}</div>
        <div class="payout-track">
            ${(() => {
                const records = payout?.daily_records || [];
                const recordMap = {};
                for (const r of records) recordMap[r.date] = r;
                let html = '';
                // Show full Mon-Fri trading week (Sun 6pm = Monday through Fri 5pm)
                const now = new Date();
                // Find Monday of current week
                const monday = new Date(now);
                const dayOfWeek = monday.getDay();
                const diffToMon = dayOfWeek === 0 ? -6 : 1 - dayOfWeek;
                monday.setDate(monday.getDate() + diffToMon);
                monday.setHours(12, 0, 0, 0);
                // Show Mon through Fri
                for (let i = 0; i < 5; i++) {
                    const d = new Date(monday);
                    d.setDate(d.getDate() + i);
                    const ds = d.toISOString().slice(0, 10);
                    const dateLabel = ds.slice(5);
                    const dayNames = ['Mon','Tue','Wed','Thu','Fri'];
                    const r = recordMap[ds];
                    if (r && r.is_profitable === true) {
                        html += `<div class="payout-day filled"><div class="payout-day-circle">&#10003;</div><span class="payout-day-date">${dayNames[i]} ${dateLabel}</span></div>`;
                    } else if (r && r.is_profitable === false) {
                        html += `<div class="payout-day red-day"><div class="payout-day-circle">&#10007;</div><span class="payout-day-date">${dayNames[i]} ${dateLabel}</span></div>`;
                    } else {
                        html += `<div class="payout-day gap-day"><div class="payout-day-circle">—</div><span class="payout-day-date">${dayNames[i]} ${dateLabel}</span></div>`;
                    }
                }
                return html;
            })()}
        </div>
        <div class="payout-text">${pProfDays}/${pTarget} profitable days${pDaysLeft > 0 ? ` (${pDaysLeft} more needed)` : ''}</div>
        <div class="perf-grid" style="margin-top:8px">
            <div class="perf-item">
                <span class="perf-label">Cycle P&L</span>
                <span class="perf-value sm ${pCyclePnl >= 0 ? 'profit' : 'loss'}">${formatCurrency(pCyclePnl)}</span>
            </div>
            <div class="perf-item">
                <span class="perf-label">Split</span>
                <span class="perf-value sm">${pSplitLabel}</span>
            </div>
            <div class="perf-item">
                <span class="perf-label">Day WR</span>
                <span class="perf-value sm">${pDayWR.toFixed(0)}%</span>
            </div>
            <div class="perf-item">
                <span class="perf-label">Cycle</span>
                <span class="perf-value sm">#${pCycleNum}</span>
            </div>
        </div>
    `;
}

function updateStatsSidebar(sc) {
    const sidebar = document.getElementById('stats-sidebar');
    if (!sidebar) return;

    // 1. Update Today's Performance card
    const netPnl = (sc.net_pnl || 0) + (sc.open_upnl || 0);
    const trades = sc.trades_today || 0;
    const wins = sc.wins || 0;
    const winRate = trades > 0 ? Math.round((wins / trades) * 100) : 0;
    const bestPnl = sc.best_trade?.pnl || 0;

    const perfValues = sidebar.querySelectorAll('.stats-card:first-child .perf-value');
    if (perfValues.length >= 4) {
        perfValues[0].textContent = formatCurrency(netPnl);
        perfValues[0].className = `perf-value ${netPnl >= 0 ? 'profit' : 'loss'}`;
        perfValues[1].textContent = trades;
        perfValues[2].textContent = `${winRate}%`;
        perfValues[3].textContent = formatCurrency(bestPnl);
        perfValues[3].className = `perf-value sm ${bestPnl >= 0 ? 'profit' : 'loss'}`;
    }

    // 2. Update Payout Progress card by id
    const payoutCard = document.getElementById('payout-card');
    if (payoutCard) {
        payoutCard.innerHTML = _renderPayoutCardInner(
            sc.profitable_days_cycle || 0,
            sc.payout_target_days || 5
        );
    }
}

// ─── AI "Why This Trade?" ──────────────────────────────────────

function handleAiToggle(btn) {
    const panel = btn.nextElementSibling;
    if (!panel) return;

    if (!panel.classList.contains('hidden')) {
        panel.classList.add('hidden');
        return;
    }

    panel.classList.remove('hidden');

    const instrument = btn.dataset.instrument;
    const data = {
        instrument: instrument,
        direction: btn.dataset.direction,
        entry: btn.dataset.entry,
        stop: btn.dataset.stop,
        target: btn.dataset.target,
        strategy: btn.dataset.strategy,
        rr: btn.dataset.rr,
    };

    // Check cache
    if (tradeExplanations[instrument]) {
        renderExplanation(panel, tradeExplanations[instrument]);
        return;
    }

    // Show loading
    panel.innerHTML = '<div class="ai-loading">Analyzing trade...</div>';

    // Call AI
    fetch('/api/ai/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            question: `Explain this trade to a beginner in 3 sentences, then list 3-4 key factors. Trade: ${data.instrument} ${data.direction} at ${data.entry}. Strategy: ${data.strategy}. Stop: ${data.stop}, Target: ${data.target}, R:R: ${data.rr}x. Respond concisely.`
        })
    })
    .then(resp => resp.json())
    .then(result => {
        const answer = result.answer || 'Could not generate explanation.';
        let explanation;
        try {
            explanation = JSON.parse(answer);
        } catch {
            explanation = { summary: answer, factors: [] };
        }
        tradeExplanations[instrument] = explanation;
        renderExplanation(panel, explanation);
    })
    .catch(() => {
        panel.innerHTML = '<div class="ai-loading">AI unavailable right now.</div>';
    });
}

function renderExplanation(panel, explanation) {
    let html = '';

    if (explanation.summary) {
        html += `<div class="ai-summary">${esc(explanation.summary)}</div>`;
    }

    if (explanation.factors && explanation.factors.length > 0) {
        html += '<div class="ai-factors">';
        for (const f of explanation.factors) {
            const strength = (f.strength || 'medium').toLowerCase();
            html += `
                <div class="ai-factor">
                    <span class="factor-badge ${strength}">${strength}</span>
                    <span style="color:var(--text-secondary)">${esc(f.label || f)}</span>
                </div>
            `;
        }
        html += '</div>';
    }

    if (!html) {
        html = `<div class="ai-summary">${esc(typeof explanation === 'string' ? explanation : JSON.stringify(explanation))}</div>`;
    }

    panel.innerHTML = html;
}

// Make available globally for onclick handlers
window.handleAiToggle = handleAiToggle;

// ═══════════════════════════════════════════════════════════════
// PERFORMANCE TAB
// ═══════════════════════════════════════════════════════════════
async function loadPerformanceTab() {
    const app = document.getElementById('app');
    app.innerHTML = `
        <div style="max-width:1000px">
            <div class="skeleton-card" style="height:120px;margin-bottom:12px"></div>
            <div class="skeleton-card" style="height:300px;margin-bottom:12px"></div>
            <div class="skeleton-card" style="height:200px"></div>
        </div>
    `;

    const [data, mcData, equityData, bayesianData, regimeData, mcEnvelope, transData] = await Promise.all([
        fetchJSON('/api/backtest-results'),
        fetchJSON('/api/monte-carlo'),
        fetchJSON('/api/equity-curve'),
        fetchJSON('/api/analysis/bayesian'),
        fetchJSON('/api/analysis/regime'),
        fetchJSON('/api/analysis/monte-carlo/envelope'),
        fetchJSON('/api/analysis/transitions'),
    ]);

    let html = '<div style="max-width:1000px">';

    // Info banner: data is from last completed backtest run
    html += '<div style="background:var(--bg-card);border:1px solid var(--border);border-radius:6px;padding:8px 14px;margin-bottom:14px;font-size:12px;color:var(--text-muted)">Performance data from last backtest run. New 15.5yr backtest in progress \u2014 results will update automatically when complete.</div>';

    if (!data || !data.available) {
        html += '<div class="empty-state">No backtest results available yet. Run the backtester first.</div>';
        html += '</div>';
        app.innerHTML = html;
        return;
    }

    // Hero stats
    html += '<div class="perf-hero">';
    html += `<div class="perf-hero-card"><div class="phc-value profit">${formatCurrency(data.net_pnl)}</div><div class="phc-label">Total Profit</div></div>`;
    html += `<div class="perf-hero-card"><div class="phc-value">${data.total_trades}</div><div class="phc-label">Total Trades</div></div>`;
    html += `<div class="perf-hero-card"><div class="phc-value">${((data.win_rate || 0)).toFixed(0)}%</div><div class="phc-label">Win Rate</div></div>`;
    html += `<div class="perf-hero-card"><div class="phc-value">${data.profit_factor.toFixed(1)}x</div><div class="phc-label">Profit Factor</div></div>`;
    html += `<div class="perf-hero-card"><div class="phc-value profit">${formatCurrency(data.avg_win)}</div><div class="phc-label">Avg Winner</div></div>`;
    html += `<div class="perf-hero-card"><div class="phc-value loss">${formatCurrency(data.avg_loss)}</div><div class="phc-label">Avg Loser</div></div>`;
    html += `<div class="perf-hero-card"><div class="phc-value loss">${formatCurrency(data.max_drawdown)}</div><div class="phc-label">Max Drawdown</div></div>`;
    html += `<div class="perf-hero-card"><div class="phc-value">${data.max_consecutive_losses}</div><div class="phc-label">Worst Streak</div></div>`;
    html += '</div>';

    // Equity curve
    const curvePoints = Array.isArray(equityData) ? equityData : (equityData?.curve || []);
    if (curvePoints.length > 0) {
        html += `
            <div class="chart-container">
                <div class="chart-title">Equity Curve</div>
                <div id="perf-equity-chart" style="height:300px"></div>
            </div>
        `;
    }

    // Monte Carlo
    if (mcData && mcData.available && mcData.configs && mcData.configs.length > 0) {
        const combined = mcData.configs.find(r => r.label?.toLowerCase().includes('combined')) || mcData.configs[0];
        if (combined) {
            html += `<div class="section-label mb-12">Monte Carlo — 10,000 Simulations</div>`;
            html += '<div class="perf-hero">';
            html += `<div class="perf-hero-card"><div class="phc-value loss">${(combined.prob_ruin || 0).toFixed(0)}%</div><div class="phc-label">Ruin Probability</div><div class="phc-sub">Breach $2,500 DD</div></div>`;
            html += `<div class="perf-hero-card"><div class="phc-value">${(combined.green_pct || 0).toFixed(0)}%</div><div class="phc-label">Green Days</div></div>`;
            html += `<div class="perf-hero-card"><div class="phc-value profit">${formatCurrency(combined.daily_median || 0)}</div><div class="phc-label">Daily Median</div></div>`;
            html += `<div class="perf-hero-card"><div class="phc-value loss">${formatCurrency(combined.dd_median || 0)}</div><div class="phc-label">Median Max DD</div></div>`;
            html += `<div class="perf-hero-card"><div class="phc-value">${(combined.prob_profit || 0).toFixed(0)}%</div><div class="phc-label">Profitable Runs</div></div>`;
            html += `<div class="perf-hero-card"><div class="phc-value">${combined.streak_median || 0}</div><div class="phc-label">Worst Streak</div><div class="phc-sub">90th: ${combined.streak_p90 || 0}</div></div>`;
            html += '</div>';

            html += `
                <div class="mc-range">
                    <div style="font-size:12px;color:var(--text-muted)">${combined.days || 60}-Day P&L Distribution</div>
                    <div class="mc-row">
                        <span>Worst 5%: <span class="mono loss">${formatCurrency(combined.pnl_p5 || 0)}</span></span>
                        <span>Median: <span class="mono">${formatCurrency(combined.pnl_p50 || 0)}</span></span>
                        <span>Best 5%: <span class="mono profit">${formatCurrency(combined.pnl_p95 || 0)}</span></span>
                    </div>
                </div>
            `;
        }
    }

    // Strategy breakdown
    if (data.strategies && data.strategies.length > 0) {
        html += '<div class="section-label mt-24 mb-12">Strategy Breakdown</div>';
        html += '<div class="strat-grid">';

        const sorted = [...data.strategies].sort((a, b) => (b.profit_factor || 0) - (a.profit_factor || 0));
        for (const s of sorted) {
            const wrClass = s.win_rate >= 60 ? 'good' : s.win_rate >= 40 ? 'ok' : 'bad';
            const barColor = s.win_rate >= 60 ? 'var(--green)' : s.win_rate >= 40 ? 'var(--amber)' : 'var(--red)';

            html += `
                <div class="strat-card">
                    <div class="strat-header">
                        <span class="strat-name">${esc(s.name.replace(/_/g, ' '))}</span>
                        <span class="strat-wr ${wrClass}">${s.win_rate.toFixed(0)}% WR</span>
                    </div>
                    <div class="strat-stats">
                        <span>${s.trades} trades</span>
                        <span>Avg win: ${formatCurrency(s.avg_win)}</span>
                        <span>PF: ${s.profit_factor.toFixed(1)}</span>
                    </div>
                    <div class="strat-bar">
                        <div class="strat-bar-fill" style="width:${Math.min(100, s.win_rate)}%;background:${barColor}"></div>
                    </div>
                </div>
            `;
        }
        html += '</div>';
    }

    // Time of day breakdown
    if (data.time_windows && data.time_windows.length > 0) {
        html += '<div class="section-label mt-24 mb-12">Best Time to Trade</div>';
        html += '<div class="tod-grid">';
        for (const tw of data.time_windows) {
            const wrClass = tw.win_rate >= 50 ? 'profit' : tw.win_rate >= 35 ? '' : 'loss';
            html += `
                <div class="tod-cell">
                    <div class="tod-window">${esc(tw.window)}</div>
                    <div class="tod-wr ${wrClass}">${tw.win_rate.toFixed(0)}%</div>
                    <div class="tod-trades">${tw.trades} trades</div>
                </div>
            `;
        }
        html += '</div>';
    }

    // ── Regime indicator panel ────────────────────────────────────────────
    if (regimeData && regimeData.available && regimeData.regimes) {
        html += '<div class="section-label mt-24 mb-12">HMM Market Regime (Current)</div>';
        html += '<div class="perf-hero">';
        for (const [inst, r] of Object.entries(regimeData.regimes)) {
            const regColor = r.regime === 'TRENDING' ? 'var(--green)' : r.regime === 'VOLATILE' ? 'var(--red)' : 'var(--amber)';
            html += `
                <div class="perf-hero-card">
                    <div class="phc-value" style="color:${regColor};font-size:14px">${esc(r.regime)}</div>
                    <div class="phc-label">${esc(inst)}</div>
                    <div class="phc-sub">Stay: ${r.stay_probability || 0}%</div>
                </div>
            `;
        }
        html += '</div>';
    }

    // ── MC envelope chart placeholder ────────────────────────────────────
    if (mcEnvelope && mcEnvelope.available && mcEnvelope.envelope) {
        const env = mcEnvelope.envelope;
        html += `
            <div class="section-label mt-24 mb-12">Monte Carlo Equity Envelope (5,000 Paths)</div>
            <div class="chart-container">
                <div id="mc-envelope-chart" style="height:250px"></div>
                <div style="margin-top:8px;display:flex;gap:16px;font-size:11px;color:var(--text-muted)">
                    <span>Ruin risk: <b class="loss">${env.ruin_probability}%</b></span>
                    <span>Median P&L: <b class="profit">$${env.median_pnl.toFixed(0)}</b></span>
                    <span>Payout eligible: <b>${env.payout_eligibility}%</b></span>
                </div>
            </div>
        `;
    }

    // ── Bayesian win rate table ───────────────────────────────────────────
    if (bayesianData && bayesianData.available && bayesianData.estimates && bayesianData.estimates.length > 0) {
        html += '<div class="section-label mt-24 mb-12">Bayesian Win Rate Estimates (95% Credible Interval)</div>';
        html += `
            <div style="overflow-x:auto">
            <table style="width:100%;border-collapse:collapse;font-size:12px;font-family:'JetBrains Mono',monospace">
            <thead>
                <tr style="color:var(--text-muted);border-bottom:1px solid var(--border)">
                    <th style="text-align:left;padding:6px 8px">Setup</th>
                    <th style="text-align:right;padding:6px 8px">Trades</th>
                    <th style="text-align:right;padding:6px 8px">Freq WR</th>
                    <th style="text-align:right;padding:6px 8px">Posterior</th>
                    <th style="text-align:right;padding:6px 8px">95% CI</th>
                    <th style="text-align:right;padding:6px 8px">P(WR>40%)</th>
                </tr>
            </thead>
            <tbody>
        `;
        for (const e of bayesianData.estimates) {
            const wrColor = e.posterior_mean >= 40 ? 'var(--green)' : e.posterior_mean >= 30 ? 'var(--amber)' : 'var(--red)';
            html += `
                <tr style="border-bottom:1px solid rgba(100,116,139,0.1)">
                    <td style="padding:5px 8px;color:var(--text-primary)">${esc(e.setup.replace(/_/g,'&nbsp;'))}</td>
                    <td style="padding:5px 8px;text-align:right;color:var(--text-secondary)">${e.n_trades}</td>
                    <td style="padding:5px 8px;text-align:right;color:var(--text-secondary)">${e.freq_win_rate}%</td>
                    <td style="padding:5px 8px;text-align:right;color:${wrColor};font-weight:600">${e.posterior_mean}%</td>
                    <td style="padding:5px 8px;text-align:right;color:var(--text-muted)">${e.ci_lo}–${e.ci_hi}%</td>
                    <td style="padding:5px 8px;text-align:right;color:var(--text-secondary)">${e.prob_above_40pct}%</td>
                </tr>
            `;
        }
        html += '</tbody></table></div>';
    }

    // ── Setup transition matrix ───────────────────────────────────────────
    if (transData && transData.available && transData.significant_transitions && transData.significant_transitions.length > 0) {
        html += '<div class="section-label mt-24 mb-12">Setup Transition Patterns (What Follows What)</div>';
        html += '<div class="strat-grid">';
        for (const t of transData.significant_transitions.slice(0, 8)) {
            html += `
                <div class="strat-card">
                    <div class="strat-header">
                        <span class="strat-name" style="font-size:11px">${esc(t.from.replace(/_/g,' '))} →</span>
                        <span class="strat-wr ok" style="font-size:10px">${(t.probability*100).toFixed(0)}%</span>
                    </div>
                    <div style="font-size:12px;color:var(--text-primary);margin-top:4px">${esc(t.to.replace(/_/g,' '))}</div>
                </div>
            `;
        }
        html += '</div>';
    }

    // Summary
    if (data.plain_english) {
        html += `<div style="margin-top:20px;padding:16px;background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius-md);font-size:13px;color:var(--text-secondary);line-height:1.6">${esc(data.plain_english)}</div>`;
    }

    html += `<div style="margin-top:16px;color:var(--text-muted);font-size:11px">Backtest period: ${esc(data.period || '')}. Past performance does not guarantee future results. Slippage and commissions included.</div>`;
    html += '</div>';

    app.innerHTML = html;
    updateLastRefresh();

    // Render equity chart
    if (curvePoints.length > 0) {
        setTimeout(() => {
            const chartEl = document.getElementById('perf-equity-chart');
            if (!chartEl || typeof ApexCharts === 'undefined') return;

            if (equityChart) { equityChart.destroy(); equityChart = null; }

            const lastPnl = curvePoints[curvePoints.length - 1].cumulative_pnl || 0;
            const lineColor = lastPnl >= 0 ? '#22c55e' : '#ef4444';

            equityChart = new ApexCharts(chartEl, {
                chart: { type: 'area', height: 300, background: 'transparent', toolbar: { show: false }, zoom: { enabled: true } },
                series: [{ name: 'Cumulative P&L', data: curvePoints.map(p => ({ x: new Date(p.time || p.timestamp).getTime(), y: p.cumulative_pnl })) }],
                xaxis: { type: 'datetime', labels: { style: { colors: '#94a3b8', fontFamily: "'JetBrains Mono', monospace", fontSize: '10px' } } },
                yaxis: { labels: { style: { colors: '#94a3b8', fontFamily: "'JetBrains Mono', monospace", fontSize: '10px' }, formatter: v => '$' + v.toFixed(0) } },
                colors: [lineColor],
                fill: { type: 'gradient', gradient: { opacityFrom: 0.35, opacityTo: 0.05 } },
                stroke: { width: 2, curve: 'smooth' },
                grid: { borderColor: 'rgba(100,116,139,0.1)', strokeDashArray: 3, xaxis: { lines: { show: false } }, yaxis: { lines: { show: true } } },
                theme: { mode: 'dark' },
                tooltip: { theme: 'dark', x: { format: 'MMM dd, HH:mm' }, y: { formatter: v => formatCurrency(v) } },
                dataLabels: { enabled: false },
            });
            equityChart.render();
        }, 100);
    }

    // Render MC envelope chart
    if (mcEnvelope && mcEnvelope.available && mcEnvelope.envelope && typeof ApexCharts !== 'undefined') {
        setTimeout(() => {
            const el = document.getElementById('mc-envelope-chart');
            if (!el) return;
            const env = mcEnvelope.envelope;
            const idxs = env.trade_indices;
            new ApexCharts(el, {
                chart: { type: 'rangeArea', height: 250, background: 'transparent', toolbar: { show: false } },
                series: [
                    { name: 'P5–P95', data: idxs.map((x, i) => ({ x, y: [env.p5[i], env.p95[i]] })), type: 'rangeArea' },
                    { name: 'P25–P75', data: idxs.map((x, i) => ({ x, y: [env.p25[i], env.p75[i]] })), type: 'rangeArea' },
                    { name: 'Median', data: idxs.map((x, i) => ({ x, y: env.p50[i] })), type: 'line' },
                ],
                colors: ['rgba(34,197,94,0.15)', 'rgba(34,197,94,0.30)', '#22c55e'],
                stroke: { width: [0, 0, 2], curve: 'smooth' },
                fill: { opacity: [0.3, 0.5, 1] },
                xaxis: { title: { text: 'Trade #', style: { color: '#94a3b8' } }, labels: { style: { colors: '#94a3b8', fontFamily: "'JetBrains Mono', monospace", fontSize: '10px' } } },
                yaxis: { labels: { style: { colors: '#94a3b8', fontFamily: "'JetBrains Mono', monospace", fontSize: '10px' }, formatter: v => '$' + v.toFixed(0) } },
                annotations: { yaxis: [{ y: env.ruin_floor, borderColor: '#ef4444', borderWidth: 1, strokeDashArray: 4, label: { text: 'Ruin Floor', style: { color: '#ef4444', background: 'transparent', fontSize: '10px' } } }] },
                grid: { borderColor: 'rgba(100,116,139,0.1)', strokeDashArray: 3 },
                theme: { mode: 'dark' },
                legend: { show: true, labels: { colors: '#94a3b8' } },
                tooltip: { theme: 'dark', y: { formatter: v => '$' + (v || 0).toFixed(0) } },
            }).render();
        }, 150);
    }
}

// ═══════════════════════════════════════════════════════════════
// SETTINGS TAB
// ═══════════════════════════════════════════════════════════════
async function loadSettingsTab() {
    const app = document.getElementById('app');

    let statusData = null;
    let healthData = null;
    try {
        [statusData, healthData] = await Promise.all([
            fetchJSON('/api/status'),
            fetchJSON('/api/system-health')
        ]);
    } catch { /* silent */ }

    const runtime = statusData?.runtime || statusData || {};
    const market = statusData?.market || statusData || {};

    let html = '';

    // Account Settings
    html += `
        <div class="settings-section">
            <div class="settings-title">Account — LucidFlex 50K</div>
            <div class="setting-row"><span class="setting-label">Starting Equity</span><span class="setting-value">$50,000</span></div>
            <div class="setting-row"><span class="setting-label">Max EOD Drawdown</span><span class="setting-value">$${MAX_DRAWDOWN.toLocaleString()} trailing</span></div>
            <div class="setting-row"><span class="setting-label">Max Contracts</span><span class="setting-value">10</span></div>
            <div class="setting-row"><span class="setting-label">Payout Target</span><span class="setting-value">5 profitable days per cycle</span></div>
            <div class="setting-row"><span class="setting-label">Payout Split</span><span class="setting-value">100% first $10K, 90/10 after</span></div>
            <div class="setting-row"><span class="setting-label">Min Hold Time</span><span class="setting-value">30 seconds (internal rule)</span></div>
        </div>
    `;

    // System Status
    html += `
        <div class="settings-section">
            <div class="settings-title">System Status</div>
            <div class="setting-row"><span class="setting-label">Engine State</span><span class="setting-value">${esc(runtime.state || 'Unknown')}</span></div>
            <div class="setting-row"><span class="setting-label">Market Session</span><span class="setting-value">${esc(market.session || '--')}</span></div>
            ${healthData ? `
                <div class="setting-row"><span class="setting-label">CPU</span><span class="setting-value">${healthData.cpu_percent?.toFixed(1) || '--'}%</span></div>
                <div class="setting-row"><span class="setting-label">Memory</span><span class="setting-value">${healthData.memory_percent?.toFixed(1) || '--'}%</span></div>
                <div class="setting-row"><span class="setting-label">Uptime</span><span class="setting-value">${healthData.uptime_seconds ? formatDuration(healthData.uptime_seconds) : '--'}</span></div>
            ` : ''}
            <div class="setting-row"><span class="setting-label">Price Source</span><span class="setting-value">yfinance 1m (primary) → Alpaca → Polygon → yfinance 5m</span></div>
            ${Object.entries(_priceTimeMeta).map(([sym, pt]) => {
                const { src, time } = _parsePriceTime(pt);
                return src ? `<div class="setting-row"><span class="setting-label">${esc(sym)} last price</span><span class="setting-value">${esc(src)}${time ? ' @ ' + esc(time) : ''}</span></div>` : '';
            }).join('')}
        </div>
    `;

    // Instruments
    html += `
        <div class="settings-section">
            <div class="settings-title">Instrument Specs</div>
            <div class="setting-row"><span class="setting-label">MES (Micro E-mini S&P 500) · $1.25/pt</span><span class="setting-value">$1.25/pt · $0.3125/tick · $0.40 RT comm</span></div>
            <div class="setting-row"><span class="setting-label">MNQ (Micro E-mini Nasdaq 100) · $0.50/pt</span><span class="setting-value">$0.50/pt · $0.125/tick · $0.40 RT comm</span></div>
            <div class="setting-row"><span class="setting-label">MGC (Micro Gold) · $1.00/pt</span><span class="setting-value">$1.00/pt · $1.00/tick · $0.40 RT comm</span></div>
        </div>
    `;

    // Session Schedule
    html += `
        <div class="settings-section">
            <div class="settings-title">Session Schedule (ET)</div>
            <table class="session-table">
                <thead><tr><th>Session</th><th>Time</th><th>Vol</th><th>Best for</th></tr></thead>
                <tbody>
                    <tr><td>Asia</td><td>6:00 PM – 2:00 AM</td><td class="session-vol-low">Low</td><td>Level rejections at ONH/ONL</td></tr>
                    <tr><td>London</td><td>2:00 AM – 7:00 AM</td><td class="session-vol-med">Medium</td><td>Momentum moves, level breaks</td></tr>
                    <tr><td>Pre-Market</td><td>7:00 AM – 9:30 AM</td><td class="session-vol-med">Med-High</td><td>Setup formation, ORB prep</td></tr>
                    <tr><td>NY Open</td><td>9:30 AM – 11:00 AM</td><td class="session-vol-high">HIGH</td><td>ORB, Level Rejection — best of day</td></tr>
                    <tr><td>Lunch</td><td>11:00 AM – 1:00 PM</td><td class="session-vol-low">Low</td><td>AVOID — breakouts mostly fail</td></tr>
                    <tr><td>Afternoon</td><td>1:00 PM – 3:00 PM</td><td class="session-vol-med">Medium</td><td>Trend continuation, EMA pullback</td></tr>
                    <tr><td>Power Hour</td><td>3:00 PM – 4:00 PM</td><td class="session-vol-high">HIGH</td><td>EOD continuation on trend days</td></tr>
                    <tr><td>Maintenance</td><td>5:00 PM – 6:00 PM</td><td class="session-vol-low">Closed</td><td>Markets closed — 1-hour break daily</td></tr>
                </tbody>
            </table>
        </div>
    `;

    // Tradovate Quick Guide
    html += `
        <div class="settings-section">
            <div class="settings-title">How to Copy a Trade in Tradovate</div>
            <div class="tv-steps">
                <div class="tv-step"><span class="tv-step-num">1</span><span>Open Tradovate. In the search box, type the symbol: <strong>ESM5</strong> (ES), <strong>NQM5</strong> (NQ), or <strong>GCM5</strong> (GC). The exact contract month changes — use the front month shown on the dashboard.</span></div>
                <div class="tv-step"><span class="tv-step-num">2</span><span>Click the instrument to open the order ticket. Select order type <strong>Limit</strong> and enter the Entry price shown on the dashboard. (Or use <strong>Market</strong> for immediate fills — you may get slightly worse price.)</span></div>
                <div class="tv-step"><span class="tv-step-num">3</span><span>Set quantity to <strong>1 contract</strong> until you're comfortable. The system sizes for more but start small.</span></div>
                <div class="tv-step"><span class="tv-step-num">4</span><span>Enable <strong>Bracket Orders</strong>: set <strong>Stop Loss</strong> to the Stop price, and <strong>Take Profit</strong> to the Target price.</span></div>
                <div class="tv-step"><span class="tv-step-num">5</span><span>Click <strong>Buy</strong> (for LONG) or <strong>Sell</strong> (for SHORT). Confirm the order.</span></div>
                <div class="tv-step"><span class="tv-step-num">6</span><span>Walk away. Do NOT move your stop loss further away. Do NOT close early. Let the bracket orders do their job.</span></div>
            </div>
            <div class="tv-warn">
                ⚠ Never hold a position less than 30 seconds — Lucid flags it as microscalping.
                Never risk more than 1% of your account on one trade.
            </div>
        </div>
    `;

    // Glossary
    html += `
        <div class="settings-section">
            <div class="settings-title">Glossary</div>
            <div class="glossary-grid">
                <div class="glossary-item"><div class="glossary-term">ATR</div><div class="glossary-def">Average True Range — how much the market moves per day on average. ES ATR ≈ 20-30 pts.</div></div>
                <div class="glossary-item"><div class="glossary-term">VWAP</div><div class="glossary-def">Volume-Weighted Average Price. The "fair value" for the day. Price tends to return to it.</div></div>
                <div class="glossary-item"><div class="glossary-term">PDH / PDL / PDC</div><div class="glossary-def">Previous Day High / Low / Close. Major support and resistance levels every trader watches.</div></div>
                <div class="glossary-item"><div class="glossary-term">ONH / ONL</div><div class="glossary-def">Overnight High / Low. Where ES/NQ traveled during the night session (6 PM – 9:30 AM ET).</div></div>
                <div class="glossary-item"><div class="glossary-term">ORB</div><div class="glossary-def">Opening Range Breakout. The high/low of the first 15-30 minutes of trading is the "opening range."</div></div>
                <div class="glossary-item"><div class="glossary-term">R:R</div><div class="glossary-def">Risk-to-Reward ratio. 2:1 means you risk $1 to make $2. We target 1.5:1 minimum.</div></div>
                <div class="glossary-item"><div class="glossary-term">EOD Drawdown</div><div class="glossary-def">Lucid's risk rule — account can't drop more than $2,500 below its peak, checked at 4 PM ET.</div></div>
                <div class="glossary-item"><div class="glossary-term">Point Value</div><div class="glossary-def">Dollar value of 1 point move. ES=$50, NQ=$20, GC=$100 per contract.</div></div>
                <div class="glossary-item"><div class="glossary-term">Tick</div><div class="glossary-def">Smallest price increment. ES=0.25 pts ($12.50), NQ=0.25 pts ($5.00), GC=0.10 pts ($10.00).</div></div>
                <div class="glossary-item"><div class="glossary-term">Tier S / A / B</div><div class="glossary-def">Signal quality. S = sniper (highest WR), A = strong setup, B = setting up (watch closely).</div></div>
                <div class="glossary-item"><div class="glossary-term">Conviction Score</div><div class="glossary-def">1.0–5.0 rating of how good a signal is. We only act on signals ≥ 3.0.</div></div>
                <div class="glossary-item"><div class="glossary-term">Profit Factor</div><div class="glossary-def">Total wins ÷ total losses. PF > 1.3 = edge. PF > 2.0 = strong strategy.</div></div>
            </div>
        </div>
    `;

    // Account Manager panel
    const execMode = (statusData?.exec_mode) || 'manual';
    const modes = ['manual', 'paper', 'tradovate', 'webhook'];
    html += `
        <div class="settings-section account-panel">
            <div class="settings-title" style="display:flex;justify-content:space-between;align-items:center">
                <span>Accounts <span style="color:var(--text-muted);font-weight:400">(0 active)</span></span>
                <button class="mode-btn" style="opacity:0.4;cursor:default" title="Not yet implemented">+ Add</button>
            </div>
            <div class="empty-state" style="padding:14px 0;font-size:12px">
                No funded accounts configured.<br>
                Add account credentials in <code style="font-family:var(--font-mono);color:var(--blue)">config/accounts.yaml</code> or connect below.
            </div>
            <div class="setting-row" style="margin-top:12px;border-top:1px solid var(--border-subtle);padding-top:14px;flex-direction:column;align-items:flex-start;gap:10px">
                <span class="setting-label">Execution Mode</span>
                <div class="mode-buttons">
                    ${modes.map(m => `<button class="mode-btn${m === execMode ? ' active' : ''}" title="Currently: ${esc(execMode)}">${m.charAt(0).toUpperCase() + m.slice(1)}</button>`).join('')}
                </div>
                <span style="font-size:11px;color:var(--text-muted)">
                    Currently: <strong style="color:var(--text-secondary)">${esc(execMode.toUpperCase())}</strong> —
                    ${execMode === 'manual' ? 'signals go to dashboard + Discord only.' :
                      execMode === 'paper'  ? 'PaperBroker auto-executes internally (simulated).' :
                      execMode === 'tradovate' ? 'Live Tradovate execution (requires API keys).' :
                                              'Webhook execution active.'}
                </span>
            </div>
        </div>
    `;

    // Strategy Guide (30 setups)
    html += '<div class="settings-section"><div class="settings-title">Strategy Guide</div><div style="font-size:11px;color:var(--text-muted);margin-bottom:10px">Click any strategy to expand details. Additional ICT strategies active: OTE, CISD, CHoCH, BoS, Killzone, Order Block, Judas Swing, MTF FVG, CRT, Liquidity Consolidation, MSS, Momentum Scalping, INVERSE_FVG.</div>';
    html += _buildStrategyGuide();
    html += `</div>`;

    app.innerHTML = html;
    updateLastRefresh();
}

function _buildStrategyGuide() {
    const setups = [
        { id: 'ORB', name: 'Opening Range Breakout', what: 'Buys/sells when price breaks out of the first 15-30 min of trading with strong volume.', why: 'The opening range sets the tone for the day. A clean break with volume often sustains.', best: 'Trending days with a clear gap or strong pre-market direction.', worst: 'Choppy days, FOMC days, low-volume Fridays.' },
        { id: 'VWAP_REVERSION', name: 'VWAP Mean Reversion', what: 'Fades moves that stretch >1.5 ATR from VWAP, looking for a return to "fair value."', why: 'Price tends to return to its average. When it stretches too far, buyers/sellers step in.', best: 'Range-bound days where price oscillates around VWAP.', worst: 'Strong trending days — VWAP acts as support/resistance, not a magnet.' },
        { id: 'LEVEL_REJECTION', name: 'Key Level Bounce', what: 'Trades bounces off major levels: PDH, PDL, ONH, ONL, round numbers.', why: 'Big traders place orders at known levels. Rejection = they defended it.', best: 'Works in trends and ranges. Best at NY Open (9:35–10:30 AM).', worst: 'When a level breaks cleanly with volume — don\'t fight that.' },
        { id: 'EMA_PULLBACK', name: 'Trend Pullback', what: 'Buys dips in uptrends or sells rallies in downtrends using the 9/21 EMA as a guide.', why: 'Strong trends pull back then continue. The pullback to the EMA is your entry.', best: 'Clear trending days where price respects the 9 and 21 moving averages.', worst: 'Choppy markets where EMAs are flat and price keeps crossing them.' },
        { id: 'DIVERGENCE', name: 'ES-NQ Divergence', what: 'When S&P and Nasdaq disagree — one breaks a level while the other fails.', why: 'ES and NQ move together 88% of the time. When they diverge, one is lying.', best: 'Normal market days without sector-specific news.', worst: 'Mega-cap tech earnings days — NQ will diverge for real reasons.' },
        { id: 'FVG_REBALANCE', name: 'Fair Value Gap Fill', what: 'Trades pullbacks into unfilled price gaps left by aggressive moves.', why: 'Sharp moves leave "imbalances" in price. The market often returns to fill them.', best: 'After impulsive moves with clear 3-candle gaps on the 5-min chart.', worst: 'Very choppy markets where gaps are constantly being created and filled.' },
        { id: 'LIQUIDITY_SWEEP', name: 'Liquidity Sweep Reversal', what: 'Catches reversals after price sweeps past a key level to trigger stop losses, then reverses.', why: 'Big players push past obvious levels to fill orders, then reverse — we trade the reversal.', best: 'Near important levels (PDH/PDL, round numbers) with volume spikes.', worst: 'When the sweep turns into a real breakout with sustained volume.' },
        { id: 'CONSOLIDATION_BREAKOUT', name: 'Range Breakout', what: 'Trades breakouts from tight consolidation ranges where price has been coiling.', why: 'Tight ranges = energy building. When price breaks out, it often moves fast.', best: 'After 30+ minutes of tight price action with declining volatility.', worst: 'During lunch hour (11 AM–1 PM) when breakouts frequently fail.' },
        { id: 'STACKED_CONFLUENCE', name: 'Stacked Confluence', what: 'Only trades when 3+ levels align: VWAP + key level + EMA + round number.', why: 'When multiple levels agree, rejection is very likely — multiple trader groups defend it.', best: 'Any time 3+ levels converge within 5 points. Rare but very high win rate.', worst: 'Fast breakout days where levels don\'t hold.' },
        { id: 'FAILED_BREAKOUT', name: 'Failed Breakout Fade', what: 'Catches false breakouts — price breaks a level, traps traders, then reverses hard.', why: 'Trapped traders\' stop losses become fuel for the reversal.', best: 'At key levels with a volume spike on the fake break.', worst: 'When the breakout is real and has sustained volume — don\'t fade that.' },
        { id: 'VWAP_EMA_MAGNET', name: 'Trend Day Pullback', what: 'Buys dips on confirmed trend days when price pulls back to the 9 EMA near VWAP.', why: 'On trend days, pullbacks to the fast EMA are high-probability continuations.', best: 'Strong trending days confirmed by 10:30 AM. Price stays one side of VWAP all day.', worst: 'Choppy days where price keeps crossing VWAP.' },
        { id: 'OR_FAILURE', name: 'Opening Range Failure', what: 'Trades the double-trap when the first ORB fails and price breaks the other side.', why: 'Double-trap: both buyers AND sellers are trapped. Maximum fuel for the real move.', best: 'After a clear false breakout of the first 15-30 min. Volume on second break > first.', worst: 'When neither side breaks cleanly — just chop inside the range.' },
        { id: 'EOD_CONTINUATION', name: 'Power Hour Trend', what: 'Trades pullbacks during power hour (2–3:30 PM) on days with a strong all-day trend.', why: 'End-of-day order imbalances push price further in the trend direction into the close.', best: 'Strong trend days with a clean pullback to the 9 EMA during power hour.', worst: 'Low-range days or days where the trend reversed at lunch.' },
        { id: 'MULTI_CONVERGENCE', name: 'Multi-Market Convergence', what: 'Trades when both ES AND NQ agree on direction simultaneously.', why: 'When all major markets align, it\'s a real macro move — not instrument-specific noise.', best: 'Rare but powerful. Happens 1-2x/week during major moves.', worst: 'Sector-specific moves where one index moves for its own reasons.' },
        { id: 'LEVEL_BREAK', name: 'Level Break Retest', what: 'Trades when price breaks through a key level with momentum, then retests it.', why: 'Broken resistance becomes support (and vice versa). The retest is a high-probability entry.', best: 'Strong trend days when levels break cleanly with volume.', worst: 'Choppy markets where levels break and immediately reverse.' },
        { id: 'MOMENTUM_BURST', name: 'Momentum Burst', what: 'Catches sharp directional moves — enters on the first pause after a burst.', why: 'Strong moves tend to continue after a brief pause. The pause isn\'t a reversal, just a breather.', best: 'Asia and London sessions when sharp moves happen on lower volume.', worst: 'News-driven spikes that reverse completely.' },
        { id: 'EXHAUSTION_REVERSAL', name: 'Exhaustion Reversal', what: 'Catches V-bottoms and V-tops after an extended move shows signs of running out of steam.', why: 'After big moves, buyers/sellers exhaust. Long wicks + declining volume = reversal signal.', best: 'After a 1.5+ ATR move with volume climax and extreme RSI at a key level.', worst: 'Trending markets where "exhaustion" is just a pullback before continuation.' },
    ];

    return setups.map((s, i) => `
        <div class="setup-guide-item">
            <div class="setup-guide-header" onclick="this.nextElementSibling.classList.toggle('open')">
                <span>${esc(s.name)} <span class="sgc">${esc(s.id)}</span></span>
                <span style="font-size:10px;color:var(--text-muted)">▼</span>
            </div>
            <div class="setup-guide-body">
                <div class="sg-row"><span class="sg-label">What:</span>${esc(s.what)}</div>
                <div class="sg-row"><span class="sg-label">Why it works:</span>${esc(s.why)}</div>
                <div class="sg-row"><span class="sg-label">Best conditions:</span>${esc(s.best)}</div>
                <div class="sg-row"><span class="sg-label">Avoid when:</span>${esc(s.worst)}</div>
            </div>
        </div>
    `).join('');
}

// ─── Price time parser ─────────────────────────────────────────
function _parsePriceTime(priceTimeStr) {
    // priceTimeStr looks like: "2026-03-17T10:23:45.123456-04:00 (yfinance/1m)"
    if (!priceTimeStr) return { src: '', time: '' };
    const srcMatch = priceTimeStr.match(/\(([^)]+)\)/);
    const src = srcMatch ? srcMatch[1] : '';
    // Extract time portion (HH:MM ET)
    let time = '';
    try {
        const isoStr = priceTimeStr.split(' (')[0].trim();
        const dt = new Date(isoStr);
        if (!isNaN(dt.getTime())) {
            time = dt.toLocaleTimeString('en-US', {
                hour: 'numeric', minute: '2-digit', hour12: true,
                timeZone: 'America/New_York'
            }) + ' ET';
        }
    } catch { /* ignore */ }
    return { src, time };
}

// ─── Auto Refresh ──────────────────────────────────────────────
function startAutoRefresh() {
    if (refreshInterval) clearInterval(refreshInterval);
    refreshInterval = setInterval(() => {
        if (currentTab === 'signals') {
            loadSignalsTab();
        }
        // Performance and settings don't auto-refresh
    }, REFRESH_MS);
}

function updateLastRefresh(dataTimestamp) {
    _lastRefreshTime = Date.now();
    _tickRefreshAge();
}

function _tickRefreshAge() {
    const age = (Date.now() - _lastRefreshTime) / 1000;
    const dot = document.querySelector('.refresh-dot');
    const label = document.querySelector('.refresh-age');
    if (!dot || !label) return;

    if (age < 30) {
        dot.className = 'refresh-dot fresh';
        label.textContent = `${Math.round(age)}s ago`;
    } else if (age < 120) {
        dot.className = 'refresh-dot aging';
        label.textContent = `${Math.round(age)}s ago`;
    } else {
        dot.className = 'refresh-dot stale';
        label.textContent = `${Math.round(age / 60)}m ago`;
    }
}

// ═══════════════════════════════════════════════════════════════
// UTILITIES
// ═══════════════════════════════════════════════════════════════

function formatCurrency(n) {
    if (n == null || isNaN(n)) return '$0';
    const val = parseFloat(n);
    const abs = Math.abs(val);
    const formatted = '$' + abs.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 0 });
    return val < 0 ? '-' + formatted : (val > 0 ? '+' + formatted : formatted);
}

function formatCurrencyExact(n) {
    if (n == null || isNaN(n)) return '$0.00';
    const val = parseFloat(n);
    const abs = Math.abs(val);
    const formatted = '$' + abs.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    return val < 0 ? '-' + formatted : formatted;
}

function formatPrice(n) {
    if (n == null || isNaN(n)) return '--';
    return parseFloat(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function formatTimeShort(date) {
    if (!date) return '--';
    try {
        return date.toLocaleTimeString('en-US', {
            hour: 'numeric',
            minute: '2-digit',
            hour12: true,
            timeZone: 'America/New_York'
        }) + ' ET';
    } catch {
        return date.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', hour12: true }) + ' ET';
    }
}

function formatTimeRange(startIso, endIso) {
    if (!startIso) return '--';
    try {
        const start = new Date(startIso);
        const opts = { hour: 'numeric', minute: '2-digit', hour12: true };
        let str = start.toLocaleTimeString('en-US', opts);
        if (endIso) {
            const end = new Date(endIso);
            str += ' \u2192 ' + end.toLocaleTimeString('en-US', opts) + ' ET';
        }
        return str;
    } catch {
        return '--';
    }
}

function computeDuration(startIso, endIso) {
    if (!startIso || !endIso) return '--';
    try {
        const diffMs = new Date(endIso) - new Date(startIso);
        if (diffMs < 0) return '--';
        const mins = Math.floor(diffMs / 60000);
        if (mins < 60) return `${mins}m`;
        const hrs = Math.floor(mins / 60);
        return `${hrs}h ${mins % 60}m`;
    } catch {
        return '--';
    }
}

function formatDuration(seconds) {
    if (!seconds) return '--';
    const hrs = Math.floor(seconds / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    if (hrs > 0) return `${hrs}h ${mins}m`;
    return `${mins}m`;
}

function formatRichText(text) {
    if (!text) return '';
    return esc(text).replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
}

function esc(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

async function fetchJSON(url) {
    try {
        const resp = await fetch(url);
        if (!resp.ok) {
            console.error(`API error: ${resp.status} for ${url}`);
            return null;
        }
        return await resp.json();
    } catch (err) {
        console.error(`Fetch failed for ${url}:`, err);
        return null;
    }
}

// ═══════════════════════════════════════════════════════════════
// Phase 7: System Health Banner
// ═══════════════════════════════════════════════════════════════

async function fetchSystemHealth() {
    const data = await fetchJSON('/api/analysis/system-audit');
    if (!data) return;
    const banner = document.getElementById('system-health-banner');
    if (!banner) return;
    const h = data.health || {};
    const status = h.status || 'UNKNOWN';
    const detail = h.details || '';
    if (status === 'HEALTHY') {
        banner.className = 'system-health-banner health-ok';
        banner.textContent = `System Health: HEALTHY — ${detail}`;
        banner.classList.remove('hidden');
    } else if (status === 'CAUTION') {
        // Use neutral styling for calibration-related caution (e.g. brain_tier) — not an alarm
        const isBrainTier = detail && detail.toLowerCase().includes('brain_tier');
        banner.className = isBrainTier ? 'system-health-banner health-ok' : 'system-health-banner health-warn';
        banner.textContent = isBrainTier ? `System: Calibrating — ${detail}` : `System Health: CAUTION \u2014 ${detail}`;
        banner.classList.remove('hidden');
    } else if (status === 'DEGRADED') {
        banner.className = 'system-health-banner health-bad';
        banner.textContent = `SYSTEM DEGRADED — ${detail}`;
        banner.classList.remove('hidden');
    } else {
        banner.classList.add('hidden');
    }
}
// Poll health every 60s
setInterval(fetchSystemHealth, 60000);
setTimeout(fetchSystemHealth, 3000);

// ═══════════════════════════════════════════════════════════════
// Paper Engine Results Section
// ═══════════════════════════════════════════════════════════════

function renderPaperSection(data) {
    if (!data) {
        return '<div class="empty-state">Failed to load paper engine data</div>';
    }

    const mode = data.exec_mode || 'manual';
    const hasData = data.has_data || false;

    // When mode is manual and no paper DB, show a clear status message
    if (!hasData) {
        return `
            <div class="paper-no-data">
                No paper trades yet — execution mode is <span class="paper-mode-badge">${esc(mode.toUpperCase())}</span>.
                Paper trades appear here when mode is set to <strong>paper</strong> in config/execution.yaml.
            </div>
        `;
    }

    const s = data.summary || {};
    const today = s.today || {};
    const week  = s.this_week || {};
    const total = s.total || {};

    function statRow(label, stats) {
        const pnlCls = (stats.pnl || 0) >= 0 ? 'green' : 'red';
        const pnlStr = formatCurrency(stats.pnl || 0);
        const wr     = (stats.win_rate || 0).toFixed(1);
        return `
            <div class="paper-stat-row">
                <span class="paper-stat-label">${label}</span>
                <span class="paper-stat-val">${stats.trades || 0} trades</span>
                <span class="paper-stat-val ${pnlCls}">${pnlStr}</span>
                <span class="paper-stat-val">WR ${wr}%</span>
            </div>
        `;
    }

    let html = `
        <div class="paper-stats-block">
            ${statRow('Today', today)}
            ${statRow('This Week', week)}
            ${statRow('Running Total', total)}
        </div>
    `;

    // Payout simulation block — reuse cached payout data if available
    if (_cachedPayout) {
        const p = _cachedPayout;
        const days = p.profitable_days || 0;
        const target = p.min_profitable_days || 5;
        const estPayout = p.estimated_payout != null ? formatCurrency(p.estimated_payout) : '--';
        html += `
            <div class="paper-payout-block">
                <span class="paper-payout-label">Payout Simulation:</span>
                Current cycle: Day <strong>${days}</strong> of <strong>${target}</strong> profitable
                | Est. payout: <span class="green">${estPayout}</span>
            </div>
        `;
    }

    // Recent paper trades
    const recent = data.recent || [];
    if (recent.length === 0) {
        html += '<div class="empty-state" style="margin-top:10px">No recent paper trades</div>';
        return html;
    }

    html += '<div class="paper-trades-list">';
    for (const t of recent) {
        const icon = t.win ? '&#x2705;' : '&#x274C;';
        const pnlCls = t.win ? 'green' : 'red';
        const pnlStr = formatCurrency(t.pnl || 0);
        const entry  = t.entry_price ? formatPrice(t.entry_price) : '--';
        const exit_  = t.exit_price  ? formatPrice(t.exit_price)  : '--';
        const dur    = t.duration    ? esc(t.duration)            : '--';
        const strat  = t.strategy    ? esc(t.strategy)            : '';
        html += `
            <div class="paper-trade-item">
                <span class="paper-trade-icon">${icon}</span>
                <span class="paper-trade-dir ${t.direction === 'LONG' ? 'green' : 'red'}">${esc(t.direction || '')}</span>
                <span class="paper-trade-sym">${esc(t.instrument || '')}</span>
                <span class="paper-trade-prices">${entry} &rarr; ${exit_}</span>
                <span class="paper-trade-pnl ${pnlCls}">${pnlStr}</span>
                <span class="paper-trade-dur">${dur}</span>
                ${strat ? `<span class="paper-trade-strat">${strat}</span>` : ''}
            </div>
        `;
    }
    html += '</div>';

    return html;
}

// ═══════════════════════════════════════════════════════════════
// Phase 7: Trades Tab — Calendar + Trade History
// ═══════════════════════════════════════════════════════════════

let tradesCalendarMonth = new Date();
let tradesCalendarData = {};

async function loadTradesTab() {
    const app = document.getElementById('app');
    app.innerHTML = `
        <div class="trades-layout">
            <div class="paper-section trades-section" id="paper-section">
                <h2 class="section-title">Paper Engine (Simulated Execution)</h2>
                <div id="paper-section-content" class="paper-section-content">Loading...</div>
            </div>
            <div class="trades-section">
                <h2 class="section-title">Open Trades</h2>
                <div id="trades-open-list" class="trades-open-list">Loading...</div>
            </div>
            <div class="trades-section">
                <h2 class="section-title">Today's Closed Trades</h2>
                <div id="trades-today" class="trades-table-wrap">Loading...</div>
            </div>
            <div class="trades-section">
                <h2 class="section-title">Historical Trades</h2>
                <div class="calendar-controls">
                    <button id="cal-prev" class="cal-nav">&lt;</button>
                    <span id="cal-month-label" class="cal-month-label"></span>
                    <button id="cal-next" class="cal-nav">&gt;</button>
                </div>
                <div id="trades-calendar" class="trades-calendar"></div>
                <div id="cal-day-detail" class="cal-day-detail"></div>
            </div>
            <div class="trades-section trades-summary-bar" id="trades-summary-bar"></div>
        </div>
    `;

    document.getElementById('cal-prev').addEventListener('click', () => {
        tradesCalendarMonth.setMonth(tradesCalendarMonth.getMonth() - 1);
        renderCalendar();
    });
    document.getElementById('cal-next').addEventListener('click', () => {
        tradesCalendarMonth.setMonth(tradesCalendarMonth.getMonth() + 1);
        renderCalendar();
    });

    const [openData, calData, todayData, paperData] = await Promise.all([
        fetchJSON('/api/trades/open'),
        fetchJSON('/api/trades/calendar'),
        fetchJSON('/api/trades/by-date/' + new Date().toISOString().slice(0, 10)),
        fetchJSON('/api/paper-trades'),
    ]);

    // Paper engine section
    const paperEl = document.getElementById('paper-section-content');
    if (paperEl) {
        paperEl.innerHTML = renderPaperSection(paperData);
    }

    // Open trades
    const openEl = document.getElementById('trades-open-list');
    if (!openEl) return; // Tab not rendered yet
    if (openData && openData.length > 0) {
        openEl.innerHTML = openData.map(t => {
            const isBE = t.breakeven_stop === true;
            const effectiveStop = t.effective_stop != null ? t.effective_stop : t.stop_price;
            const stopLabel = isBE ? 'Stop (BE)' : 'Stop';
            const beBadge = isBE ? ` <span class="be-badge">Stop → BE</span>` : '';

            const tp1Hit = t.tp1_hit;
            const tp2Hit = t.tp2_hit;
            const tp1Price = t.tp1_price;
            const tp2Price = t.tp2_price;
            const tp3Price = t.tp3_price;
            let tpLine = '';
            if (tp1Price || tp2Price || tp3Price) {
                const parts = [
                    tp1Price ? `<span class="${tp1Hit ? 'tp-hit' : 'tp-pending'}">${tp1Hit ? 'TP1 &#10003;' : 'TP1 ' + (tp1Price||0).toFixed(2)}</span>` : '',
                    tp2Price ? `<span class="${tp2Hit ? 'tp-hit' : 'tp-pending'}">${tp2Hit ? 'TP2 &#10003;' : 'TP2 ' + (tp2Price||0).toFixed(2)}</span>` : '',
                    tp3Price ? `<span class="tp-pending">TP3 ${(tp3Price||0).toFixed(2)}</span>` : '',
                ].filter(Boolean);
                tpLine = `<div class="ot-tp">${parts.join(' | ')}</div>`;
            }

            return `
                <div class="open-trade-card ${t.direction === 'LONG' ? 'long' : 'short'}">
                    <div class="ot-header">
                        <span class="ot-sym">${esc(t.instrument)} ${esc(t.direction)}${beBadge}</span>
                        <span class="ot-pnl ${(t.unrealized_pnl||0) >= 0 ? 'green' : 'red'}">$${(t.unrealized_pnl||0).toFixed(0)}</span>
                    </div>
                    <div class="ot-details">
                        Entry: ${(t.entry_price||0).toFixed(2)} | ${stopLabel}: ${(effectiveStop||0).toFixed(2)} | Target: ${(t.target_price||0).toFixed(2)}
                    </div>
                    ${tpLine}
                    <div class="ot-meta">
                        ${esc(t.strategy||'')} | Tier ${esc(t.tier||'?')} | Score ${(t.score||0).toFixed(0)}
                    </div>
                </div>
            `;
        }).join('');
    } else {
        openEl.innerHTML = '<div class="empty-state">No open trades</div>';
    }

    // Today's trades
    const todayEl = document.getElementById('trades-today');
    if (!todayEl) return;
    if (todayData && todayData.trades && todayData.trades.length > 0) {
        todayEl.innerHTML = renderTradeTable(todayData.trades, todayData.summary);
    } else {
        todayEl.innerHTML = '<div class="empty-state">No trades today</div>';
    }

    // Calendar
    tradesCalendarData = (calData && calData.days) || {};
    renderCalendar();

    // Summary bar
    renderTradesSummary(calData);
}

function renderTradeTable(trades, summary) {
    let html = '<table class="trades-table"><thead><tr>';
    html += '<th>#</th><th>Symbol</th><th>Dir</th><th>Strategy</th><th>PnL</th><th>R</th><th>Session</th><th>Exit</th>';
    html += '</tr></thead><tbody>';
    trades.forEach((t, i) => {
        const pnl = (t.realized_pnl_dollars != null ? t.realized_pnl_dollars : t.pnl) || 0;
        const cls = pnl > 0 ? 'green' : pnl < 0 ? 'red' : '';
        html += `<tr>
            <td>${i + 1}</td>
            <td>${esc(t.instrument)}</td>
            <td class="${t.direction === 'LONG' ? 'green' : 'red'}">${esc(t.direction)}</td>
            <td>${esc(t.strategy)}</td>
            <td class="${cls}">$${pnl.toFixed(0)}</td>
            <td>${(t.r_multiple || 0).toFixed(1)}R</td>
            <td>${esc(t.session || '')}</td>
            <td>${esc(t.exit_reason || '')}</td>
        </tr>`;
    });
    html += '</tbody></table>';
    if (summary) {
        const wr = ((summary.win_rate || 0) * 100).toFixed(1);
        html += `<div class="trades-day-summary">
            ${summary.total} trades | ${summary.wins}W ${summary.losses}L | ${wr}% WR |
            Net: <span class="${summary.pnl >= 0 ? 'green' : 'red'}">$${(summary.pnl||0).toFixed(0)}</span>
        </div>`;
    }
    return html;
}

function renderCalendar() {
    const el = document.getElementById('trades-calendar');
    const label = document.getElementById('cal-month-label');
    const d = tradesCalendarMonth;
    const year = d.getFullYear();
    const month = d.getMonth();
    label.textContent = d.toLocaleDateString('en-US', { year: 'numeric', month: 'long' });

    const firstDay = new Date(year, month, 1).getDay();
    const daysInMonth = new Date(year, month + 1, 0).getDate();

    let html = '<div class="cal-grid">';
    html += ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'].map(d => `<div class="cal-hdr">${d}</div>`).join('');

    // Adjust for Monday start
    const startOffset = (firstDay + 6) % 7;
    for (let i = 0; i < startOffset; i++) html += '<div class="cal-cell empty"></div>';

    // Build set of blow dates from cached drawdown data
    const blowDates = new Set();
    const blowByDate = {};
    if (typeof _cachedDrawdown !== 'undefined' && _cachedDrawdown && _cachedDrawdown.blow_history) {
        for (const b of _cachedDrawdown.blow_history) {
            if (b.date) {
                blowDates.add(b.date);
                blowByDate[b.date] = b;
            }
        }
    }

    for (let day = 1; day <= daysInMonth; day++) {
        const dateStr = `${year}-${String(month + 1).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
        const dayData = tradesCalendarData[dateStr];
        const isWeekend = new Date(year, month, day).getDay() % 6 === 0;
        const isToday = dateStr === new Date().toISOString().slice(0, 10);
        const isBlow = blowDates.has(dateStr);

        let cls = 'cal-cell';
        let content = `<span class="cal-day-num">${day}</span>`;
        let titleExtra = '';

        if (isBlow) {
            cls += ' cal-blow';
            const blowInfo = blowByDate[dateStr];
            content += `<span class="cal-blow-marker">&#x2620;</span>`;
            titleExtra = ` | BLOWN at ${blowInfo.time || ''} — P&L $${(blowInfo.total_pnl || 0).toFixed(0)}`;
        }

        if (dayData) {
            cls += dayData.pnl > 0 ? ' cal-green' : dayData.pnl < 0 ? ' cal-red' : ' cal-flat';
            const pnlStr = dayData.pnl >= 0 ? `+$${dayData.pnl.toFixed(0)}` : `-$${Math.abs(dayData.pnl).toFixed(0)}`;
            content += `<span class="cal-pnl">${pnlStr}</span>`;
            content += `<span class="cal-trades">${dayData.trades}tr</span>`;
        } else if (isWeekend) {
            cls += ' cal-weekend';
        }
        if (isToday) cls += ' cal-today';

        html += `<div class="${cls}" data-date="${dateStr}" title="${dateStr}: ${dayData ? dayData.trades + ' trades, $' + dayData.pnl.toFixed(0) : 'no trades'}${titleExtra}">${content}</div>`;
    }
    html += '</div>';
    el.innerHTML = html;

    // Click handler for day cells
    el.querySelectorAll('.cal-cell[data-date]').forEach(cell => {
        cell.addEventListener('click', async () => {
            const date = cell.dataset.date;
            const detail = document.getElementById('cal-day-detail');
            detail.innerHTML = '<div class="loading">Loading...</div>';
            const data = await fetchJSON(`/api/trades/by-date/${date}`);
            if (data && data.trades && data.trades.length > 0) {
                detail.innerHTML = `<h3>${date} — ${data.summary.total} trades | ${data.summary.wins}W ${data.summary.losses}L | $${(data.summary.pnl||0).toFixed(0)}</h3>` + renderTradeTable(data.trades, data.summary);
            } else {
                detail.innerHTML = `<div class="empty-state">No trades on ${date}</div>`;
            }
        });
    });
}

function renderTradesSummary(calData) {
    const bar = document.getElementById('trades-summary-bar');
    if (!calData || !calData.days) { bar.innerHTML = ''; return; }
    const days = Object.values(calData.days);
    const totalTrades = days.reduce((s, d) => s + d.trades, 0);
    const totalWins = days.reduce((s, d) => s + d.wins, 0);
    const totalLosses = days.reduce((s, d) => s + d.losses, 0);
    const totalPnl = days.reduce((s, d) => s + d.pnl, 0);
    const wr = totalTrades > 0 ? (totalWins / totalTrades * 100).toFixed(1) : '0.0';
    const greenDays = days.filter(d => d.pnl > 0).length;
    const redDays = days.filter(d => d.pnl < 0).length;
    const bestDay = days.reduce((best, d) => d.pnl > best.pnl ? d : best, { pnl: -Infinity });
    const worstDay = days.reduce((worst, d) => d.pnl < worst.pnl ? d : worst, { pnl: Infinity });

    // Blow stats from cached drawdown
    let blowText = '';
    if (typeof _cachedDrawdown !== 'undefined' && _cachedDrawdown && _cachedDrawdown.blow_stats) {
        const bs = _cachedDrawdown.blow_stats;
        if (bs.total_blows > 0) {
            blowText = `<span class="red">Blown: ${bs.total_blows}x | Avg ${bs.avg_days_between_blows}d between | Longest clean: ${bs.longest_clean_streak}d</span>`;
        } else {
            blowText = `<span class="green">No blows recorded</span>`;
        }
    }

    bar.innerHTML = `
        <span>Total: ${totalTrades} trades | ${totalWins}W ${totalLosses}L | ${wr}% WR</span>
        <span>Net: <span class="${totalPnl >= 0 ? 'green' : 'red'}">$${totalPnl.toFixed(0)}</span></span>
        <span>${greenDays} green days | ${redDays} red days</span>
        <span>Best: $${bestDay.pnl === -Infinity ? 0 : bestDay.pnl.toFixed(0)} | Worst: $${worstDay.pnl === Infinity ? 0 : worstDay.pnl.toFixed(0)}</span>
        ${blowText}
    `;
}

// ═══════════════════════════════════════════════════════════════
// Phase 7: Enhanced Performance Tab Panels
// ═══════════════════════════════════════════════════════════════

// Inject extra panels after the existing performance tab loads
const _origLoadPerf = typeof loadPerformanceTab === 'function' ? loadPerformanceTab : null;

// We'll add panels by appending to #app after the original performance tab renders
async function loadPhase7PerfPanels() {
    // Wait a tick for original content to render
    await new Promise(r => setTimeout(r, 200));
    const app = document.getElementById('app');
    if (!app || currentTab !== 'performance') return;

    const [accuracy, markov, ensemble, rangePred, auditData] = await Promise.all([
        fetchJSON('/api/analysis/accuracy'),
        fetchJSON('/api/analysis/trade-markov'),
        fetchJSON('/api/analysis/ensemble-config'),
        fetchJSON('/api/analysis/range-predictions'),
        fetchJSON('/api/analysis/system-audit'),
    ]);

    let panels = '<div class="phase7-panels">';

    // ── Accuracy Dashboard ──────────────────────────────────
    panels += '<div class="perf-panel"><h3>Model Accuracy</h3>';
    if (accuracy && accuracy.models && Object.keys(accuracy.models).length > 0) {
        panels += '<table class="mini-table"><thead><tr><th>Model</th><th>Last 20</th><th>Last 50</th><th>Status</th></tr></thead><tbody>';
        for (const [name, m] of Object.entries(accuracy.models)) {
            const a20 = ((m.accuracy_20 || 0) * 100).toFixed(1);
            const a50 = ((m.accuracy_50 || 0) * 100).toFixed(1);
            const st = m.status || '?';
            const cls = st === 'ACTIVE' ? 'green' : st.includes('BELOW') ? 'red' : '';
            panels += `<tr><td>${esc(name)}</td><td>${a20}%</td><td>${a50}%</td><td class="${cls}">${esc(st)}</td></tr>`;
        }
        panels += '</tbody></table>';
    } else {
        panels += '<div class="empty-state">No accuracy data</div>';
    }
    panels += '</div>';

    // ── Markov Panel ────────────────────────────────────────
    panels += '<div class="perf-panel"><h3>Trade Sequence (Markov)</h3>';
    if (markov && markov.models && markov.models.combined) {
        const cm = markov.models.combined;
        const m = cm.matrix_2x2;
        const pred = cm.prediction || {};
        panels += `
            <div class="markov-info">
                <div>Regime: <strong>${esc(cm.regime || 'NEUTRAL')}</strong></div>
                <div>P(next win): <strong>${((pred.p_next_win || 0.5) * 100).toFixed(1)}%</strong></div>
                <div class="markov-streak">${esc(pred.streak_info || '')}</div>
            </div>`;
        if (m) {
            panels += `<table class="mini-table markov-matrix">
                <thead><tr><th></th><th>→ WIN</th><th>→ LOSS</th></tr></thead>
                <tbody>
                    <tr><td>WIN →</td><td>${(m[0][0]).toFixed(2)}</td><td>${(m[0][1]).toFixed(2)}</td></tr>
                    <tr><td>LOSS →</td><td>${(m[1][0]).toFixed(2)}</td><td>${(m[1][1]).toFixed(2)}</td></tr>
                </tbody>
            </table>`;
        }
        if (cm.steady_state_win_pct != null) {
            panels += `<div>Steady state: ${(cm.steady_state_win_pct * 100).toFixed(1)}% WIN</div>`;
        }
    } else {
        panels += '<div class="empty-state">No Markov data</div>';
    }
    panels += '</div>';

    // ── Ensemble Config Panel ───────────────────────────────
    panels += '<div class="perf-panel"><h3>Ensemble Model</h3>';
    if (ensemble && ensemble.available) {
        panels += '<div class="ensemble-weights">';
        for (const [comp, w] of Object.entries(ensemble.weights || {}).sort((a, b) => b[1] - a[1])) {
            const pct = (w * 100).toFixed(0);
            const barW = Math.round(w * 200);
            panels += `<div class="ew-row"><span class="ew-label">${esc(comp)}</span><div class="ew-bar" style="width:${barW}px"></div><span class="ew-pct">${pct}%</span></div>`;
        }
        panels += `</div>
            <div class="ensemble-meta">
                Bayesian: ${ensemble.bayesian_count || 0} |
                Markov: ${ensemble.markov_count || 0} |
                MC: ${ensemble.mc_count || 0}
            </div>`;
    } else {
        panels += '<div class="empty-state">Ensemble not loaded</div>';
    }
    panels += '</div>';

    // ── Range Predictions ───────────────────────────────────
    panels += '<div class="perf-panel"><h3>Price Range Predictions</h3>';
    if (rangePred && rangePred.current && rangePred.current.length > 0) {
        panels += '<table class="mini-table"><thead><tr><th>Symbol</th><th>Pred Low</th><th>Conf</th><th>Pred High</th><th>Conf</th></tr></thead><tbody>';
        for (const p of rangePred.current) {
            panels += `<tr>
                <td>${esc(p.symbol)}</td>
                <td>${(p.predicted_low||0).toFixed(1)}</td>
                <td>${(p.predicted_low_confidence||0).toFixed(0)}%</td>
                <td>${(p.predicted_high||0).toFixed(1)}</td>
                <td>${(p.predicted_high_confidence||0).toFixed(0)}%</td>
            </tr>`;
        }
        panels += '</tbody></table>';
        if (rangePred.accuracy && rangePred.accuracy.n > 0) {
            panels += `<div class="range-accuracy">Historical: ${rangePred.accuracy.n} predictions, ${((rangePred.accuracy.high_within_1pct||0)*100).toFixed(0)}% within 1%</div>`;
        }
    } else {
        panels += '<div class="empty-state">No range predictions yet</div>';
    }
    panels += '</div>';

    panels += '</div>'; // close phase7-panels
    app.insertAdjacentHTML('beforeend', panels);
}

// Hook into performance tab loading
const _origPerfInterval = setInterval(() => {
    if (typeof loadPerformanceTab !== 'undefined' && !loadPerformanceTab._phase7_hooked) {
        const orig = loadPerformanceTab;
        window.loadPerformanceTab = async function() {
            await orig.call(this);
            loadPhase7PerfPanels();
        };
        window.loadPerformanceTab._phase7_hooked = true;
        clearInterval(_origPerfInterval);
    }
}, 100);
setTimeout(() => clearInterval(_origPerfInterval), 5000);

// ═══════════════════════════════════════════════════════════════
// Task 3d: Strategy Performance Heatmap
// ═══════════════════════════════════════════════════════════════

function renderStrategyHeatmap(data) {
    if (!data || !data.rows || data.rows.length === 0) {
        return '<div class="empty-state" style="margin-top:16px">No heatmap data — run trades first.</div>';
    }
    const sessions = ['Asia', 'London', 'NY Open', 'NY PM', 'After Hours'];
    let html = '<div class="section-label mt-24 mb-12">Strategy vs Session Heatmap</div>';
    html += '<div style="overflow-x:auto"><table class="heatmap-table"><thead><tr>';
    html += '<th class="strategy-name">Strategy</th>';
    for (const s of sessions) {
        html += `<th>${esc(s)}</th>`;
    }
    html += '</tr></thead><tbody>';

    for (const row of data.rows) {
        html += '<tr>';
        html += `<td class="strategy-name">${esc((row.strategy || '').replace(/_/g, ' '))}</td>`;
        for (const s of sessions) {
            const cell = (row.sessions || {})[s];
            if (!cell || cell.wr === null || cell.wr === undefined) {
                html += '<td class="hm-gray">—</td>';
            } else {
                const cls = cell.wr > 55 ? 'hm-green' : cell.wr >= 45 ? 'hm-yellow' : 'hm-red';
                const total = (cell.wins || 0) + (cell.losses || 0);
                html += `<td class="${cls}" title="${cell.wins}W / ${cell.losses}L (${total} trades)">${cell.wr}%</td>`;
            }
        }
        html += '</tr>';
    }
    html += '</tbody></table></div>';
    return html;
}

// ═══════════════════════════════════════════════════════════════
// Task 3f: OpenClaw Suggestions Panel
// ═══════════════════════════════════════════════════════════════

function renderOpenClawPanel(data) {
    const suggestions = data && data.suggestions ? data.suggestions : [];
    let html = '<div class="openclaw-panel">';
    html += '<div class="openclaw-title">OpenClaw Suggestions <span style="font-weight:400;opacity:0.6">(auto-updated)</span></div>';
    if (suggestions.length === 0) {
        html += '<div class="openclaw-item" style="opacity:0.5">No suggestions available.</div>';
    } else {
        for (const s of suggestions) {
            html += `<div class="openclaw-item">• ${esc(s.text || '')}</div>`;
        }
    }
    html += '</div>';
    return html;
}

// ═══════════════════════════════════════════════════════════════
// Task 3g: Enrichment Column Tracking (Predictive Features)
// ═══════════════════════════════════════════════════════════════

function renderEnrichmentTracking(data) {
    if (!data || !data.instruments || data.instruments.length === 0) {
        return '<div class="enrichment-tracking"><div class="section-label mb-8">Predictive Features</div><div style="font-size:11px;color:var(--text-muted)">No enrichment data available.</div></div>';
    }
    let html = '<div class="enrichment-tracking"><div class="section-label mt-24 mb-8">Predictive Features</div>';
    for (const inst of data.instruments) {
        const rvol = inst.rvol != null ? `RVOL ${inst.rvol}x` : 'RVOL —';
        let cvdStr = 'CVD —';
        if (inst.cvd != null) {
            cvdStr = inst.cvd > 0 ? 'CVD \u25b2' : inst.cvd < 0 ? 'CVD \u25bc' : 'CVD \u2014';
        }
        const ictMax = inst.ict_max || 9;
        const ict = inst.ict_confluence != null ? `ICT ${inst.ict_confluence}/${ictMax}` : `ICT —/${ictMax}`;
        const kz = inst.killzone ? inst.killzone.replace(/_/g, ' ') : 'No KZ';
        html += `<div class="enrichment-row">
            <span class="enrichment-inst">${esc(inst.instrument || '')}</span>
            <span>${esc(rvol)}</span>
            <span>${esc(cvdStr)}</span>
            <span>${esc(ict)}</span>
            <span>${esc(kz)}</span>
        </div>`;
    }
    html += '</div>';
    return html;
}

// ─── Wire into loadPerformanceTab (tasks 3d + 3g) ─────────────
const _origPerfInterval3d = setInterval(() => {
    if (typeof loadPerformanceTab !== 'undefined' && !loadPerformanceTab._3d_hooked) {
        const orig = loadPerformanceTab;
        window.loadPerformanceTab = async function() {
            await orig.call(this);
            // Fetch and render heatmap + enrichment tracking
            try {
                const [heatmapData, enrichData] = await Promise.all([
                    fetchJSON('/api/performance/heatmap'),
                    fetchJSON('/api/enrichment/tracking'),
                ]);
                const app = document.getElementById('app');
                if (app) {
                    const container = app.querySelector('div[style*="max-width"]') || app.firstElementChild || app;
                    container.insertAdjacentHTML('beforeend', renderStrategyHeatmap(heatmapData));
                    container.insertAdjacentHTML('beforeend', renderEnrichmentTracking(enrichData));
                }
            } catch (e) { /* silent */ }
        };
        window.loadPerformanceTab._3d_hooked = true;
        clearInterval(_origPerfInterval3d);
    }
}, 150);
setTimeout(() => clearInterval(_origPerfInterval3d), 5000);

// ─── Wire OpenClaw panel into signals tab layout ───────────────
const _origRenderSignals3f = typeof renderSignalsLayout === 'function' ? renderSignalsLayout : null;
if (_origRenderSignals3f && !renderSignalsLayout._3f_hooked) {
    window.renderSignalsLayout = function(instResponse, scorecard, openTrades, recentTrades) {
        _origRenderSignals3f(instResponse, scorecard, openTrades, recentTrades);
        // Append OpenClaw panel to col-signals after render
        fetchJSON('/api/openclaw/suggestions').then(data => {
            const col = document.querySelector('.col-signals');
            if (col) col.insertAdjacentHTML('beforeend', renderOpenClawPanel(data));
        }).catch(() => {});
    };
    window.renderSignalsLayout._3f_hooked = true;
}
