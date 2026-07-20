// @ts-nocheck
/* The Lounge — a living pixel office for the 30 strategy setups, ported from the ABL HQ
 * activity floor (sprites are MIT pixel-agents). Each sim is a character with a
 * recolored shirt+hair (skin untouched — no aliens) plus optional punk/goth/
 * cosplay flair, tattoos, piercings. During market hours every sim sits at a
 * desk facing it and types with a job thought-bubble; when the market is closed
 * they read / call / sleep / game / paint / dance / work out / eat & toss trash
 * / indulge across the lounge, cafeteria, reading nook, gaming-theater, gym,
 * dancefloor and bathroom. Cats roam. Furniture is drawn straight from the
 * /assets PNGs, so desks actually render. */
import { useEffect, useMemo, useRef, useState } from "react";

type AnyObj = Record<string, any>;

// The futures strategies (SetupType enum in src/signals/models.py) — each is a
// character on the floor. Static so the lounge never depends on live data being
// populated; win-rate/pnl is overlaid from /api/performance/heatmap when present.
const SETUPS = [
  "ORB", "VWAP_REVERSION", "LEVEL_REJECTION", "EMA_PULLBACK", "DIVERGENCE", "FVG_REBALANCE",
  "LIQUIDITY_SWEEP", "CONSOLIDATION_BREAKOUT", "STACKED_CONFLUENCE", "FAILED_BREAKOUT",
  "VWAP_EMA_MAGNET", "OR_FAILURE", "EOD_CONTINUATION", "MULTI_CONVERGENCE", "LEVEL_BREAK",
  "MOMENTUM_BURST", "EXHAUSTION_REVERSAL", "MOMENTUM_SCALPING", "FAIR_VALUE_GAP", "INVERSE_FVG",
  "LIQUIDITY_CONSOLIDATION", "MARKET_STRUCTURE_SHIFT", "CANDLE_RANGE_THEORY", "OPTIMAL_TRADE_ENTRY",
  "CISD", "CHOCH", "BOS", "KILLZONE", "ORDER_BLOCK", "JUDAS_SWING",
];
const titleCase = (s: string) => s.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
const STRATEGIES: AnyObj[] = SETUPS.map((s) => ({ sim_id: s, name: titleCase(s), signal_mode: s, symbols: ["ES", "NQ", "GC"], pnl_pct: 0 }));

export function LoungeTab() {
  const sims = STRATEGIES;
  const simsRef = useRef<AnyObj[]>(STRATEGIES);
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const subRef = useRef<HTMLDivElement>(null);
  const rebuildRef = useRef<(() => void) | null>(null);
  const [sel, setSel] = useState<AnyObj | null>(null); // clicked character -> detail modal

  // Overlay REAL per-setup results from actual closed trades (these strategies
  // share one eval account, so there's no per-strategy balance). P&L only counts
  // money actually made/lost — a setup with no closed trades stays "untested".
  useEffect(() => {
    let alive = true;
    // fingerprint of the overlay so we only rebuild when the stats actually change —
    // an unconditional rebuild every 60s teleports the whole floor off-hours
    // (HQ abl_activity.js: "DON'T rebuild (that was the reset)")
    let lastFp = JSON.stringify(simsRef.current.map((s) => [s.net, s.total_trades, s.win_rate]));
    const load = () =>
      fetch("/api/trades/recent?limit=2000").then((r) => r.json()).then((d) => {
        if (!alive) return;
        const trades: AnyObj[] = Array.isArray(d) ? d : (d?.trades ?? []);
        const agg: AnyObj = {};
        for (const t of trades) {
          if (t.exit_price == null) continue;                 // closed trades only = real $
          const k = t.signal_mode; if (!k) continue;
          const a = agg[k] || (agg[k] = { net: 0, wins: 0, n: 0 });
          const pnl = Number(t.realized_pnl_dollars ?? 0);
          a.net += pnl; a.n += 1; if (pnl > 0) a.wins += 1;
        }
        for (const s of simsRef.current) {
          const a = agg[s.sim_id];
          if (a && a.n > 0) { s.net = a.net; s.total_trades = a.n; s.win_rate = Math.round((100 * a.wins) / a.n); }
          else { s.net = null; s.total_trades = null; s.win_rate = null; } // untested → no P&L
        }
        const fp = JSON.stringify(simsRef.current.map((s) => [s.net, s.total_trades, s.win_rate]));
        if (fp !== lastFp) { lastFp = fp; rebuildRef.current?.(); }
      }).catch(() => {});
    load();
    const id = setInterval(load, 60000);
    return () => { alive = false; clearInterval(id); };
  }, []);

  useEffect(() => {
    const cv = canvasRef.current, tipEl = tipRef.current, subEl = subRef.current, wrap = wrapRef.current;
    if (!cv || !wrap) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;

    const A = "/assets/", TILE = 16, COLS = 46, ROWS = 27;
    let W = 0, H = 0, ZOOM = 2, OX = 0, OY = 0;
    const IMG: AnyObj = {};
    const img = (p: string) => { const i = new Image(); i.src = A + p; IMG[p] = i; return i; };
    const FLOOR = img("floors/floor_3.png");
    const CHARS = [0, 1, 2, 3, 4, 5].map((n) => img("characters/char_" + n + ".png"));
    const F: AnyObj = {
      desk: img("furniture/DESK/DESK_FRONT.png"), sofa: img("furniture/SOFA/SOFA_FRONT.png"),
      coffee: img("furniture/COFFEE_TABLE/COFFEE_TABLE.png"), pc: img("furniture/PC/PC_FRONT_ON_1.png"),
      pc2: img("furniture/PC/PC_FRONT_ON_2.png"), pc3: img("furniture/PC/PC_FRONT_ON_3.png"),
      plantL: img("furniture/LARGE_PLANT/LARGE_PLANT.png"), plant: img("furniture/PLANT/PLANT.png"),
      plant2: img("furniture/PLANT_2/PLANT_2.png"), hplant: img("furniture/HANGING_PLANT/HANGING_PLANT.png"),
      cactus: img("furniture/CACTUS/CACTUS.png"), pot: img("furniture/POT/POT.png"),
      board: img("furniture/WHITEBOARD/WHITEBOARD.png"), shelf: img("furniture/BOOKSHELF/BOOKSHELF.png"),
      shelf2: img("furniture/DOUBLE_BOOKSHELF/DOUBLE_BOOKSHELF.png"), coffeeM: img("furniture/COFFEE/COFFEE.png"),
      table: img("furniture/TABLE_FRONT/TABLE_FRONT.png"), chair: img("furniture/WOODEN_CHAIR/WOODEN_CHAIR_FRONT.png"),
      cchair: img("furniture/CUSHIONED_CHAIR/CUSHIONED_CHAIR_FRONT.png"), bin: img("furniture/BIN/BIN.png"),
      paintL: img("furniture/LARGE_PAINTING/LARGE_PAINTING.png"), paintS: img("furniture/SMALL_PAINTING/SMALL_PAINTING.png"),
      paintS2: img("furniture/SMALL_PAINTING_2/SMALL_PAINTING_2.png"), clock: img("furniture/CLOCK/CLOCK.png"),
    };

    const FW = 16, FH = 32, DIR = { DOWN: 0, LEFT: 1, RIGHT: 2, UP: 3 };
    const ROW_FOR: AnyObj = { 0: 0, 1: 2, 2: 2, 3: 1 }; // sheet rows are DOWN,UP,RIGHT; LEFT=RIGHT flipped
    const flipped = (d: number) => d === DIR.LEFT;

    const SHIRTS = ["#c0473a", "#3a6cb0", "#6be3a0", "#b794ff", "#ffae42", "#5fd0ff", "#ff7a93", "#8a93b8", "#d97b3a", "#2f8f5a", "#e8b84a", "#b06acb", "#e85aa0", "#4a4f5e"];
    const HAIRS = ["#2a1f18", "#5a3a1f", "#15131c", "#caa46a", "#b04a4a", "#7a4aff", "#2f8f5a", "#d44", "#888"];
    const STYLES = ["none", "none", "punk", "goth", "cosplay", "none", "punk", "goth"];
    const VICES = ["read", "phone", "sleep", "game", "weed", "cig", "bong", "drink", "banter", "flirt", "chill", "gum", "workout", "dance"];
    const hashi = (s: string) => { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0; return Math.abs(h); };

    // Sprite registry (mirrors ABL HQ static/sprites.json): /assets/sprites.json lets
    // ABL (or Asif) restyle a sim or override the palettes by editing ONE file — no TSX
    // edits. Canonical source: frontend/public/assets/sprites.json (ABL:
    // propose_code_change repo=futures, file=frontend/public/assets/sprites.json);
    // `npm run build` copies it into dashboard/web/assets/. Unknown names are harmless;
    // unlisted sims keep their deterministic name-hash look. Fetched at boot (below).
    let SPRITES: AnyObj = {};

    // job thoughts — about the trade setup, not the money (ICT / price-action)
    const JOB: AnyObj = {
      ORB: "opening-range break?", VWAP_REVERSION: "back to VWAP", LEVEL_REJECTION: "will it reject?",
      EMA_PULLBACK: "pullback to EMA", DIVERGENCE: "momentum diverging", FVG_REBALANCE: "fill the gap",
      LIQUIDITY_SWEEP: "sweep the lows", CONSOLIDATION_BREAKOUT: "coiling tight…", STACKED_CONFLUENCE: "stacking confluence",
      FAILED_BREAKOUT: "trap above highs", VWAP_EMA_MAGNET: "magnet to VWAP", OR_FAILURE: "OR failing?",
      EOD_CONTINUATION: "late-day push", MULTI_CONVERGENCE: "everything aligns", LEVEL_BREAK: "breaking the level",
      MOMENTUM_BURST: "burst of momo", EXHAUSTION_REVERSAL: "buyers exhausted", MOMENTUM_SCALPING: "quick scalp",
      FAIR_VALUE_GAP: "into the FVG", INVERSE_FVG: "inverted FVG", LIQUIDITY_CONSOLIDATION: "liquidity building",
      MARKET_STRUCTURE_SHIFT: "structure shifted", CANDLE_RANGE_THEORY: "CRT setup", OPTIMAL_TRADE_ENTRY: "62-79% retrace",
      CISD: "change in delivery", CHOCH: "change of character", BOS: "break of structure", KILLZONE: "in the killzone",
      ORDER_BLOCK: "tapping the OB", JUDAS_SWING: "judas fakeout",
    };
    const GENERIC = ["reading the tape", "checking the chain", "greeks look ok", "clean setup?", "where's my stop?", "0DTE flow…", "VWAP reclaim?", "watching SPY", "delta neutral?", "volume confirming?"];
    const thoughtFor = (a: AnyObj) => { const sm = (a.signal || "").toUpperCase();
      for (const k in JOB) if (sm.includes(k)) return JOB[k];
      return GENERIC[hashi(a.name + a.signal) % GENERIC.length]; };

    // Per-agent recolor: tint ONLY the shirt + hair bands (source-atop, so skin and
    // background are untouched — no alien skin). Cached per sheet+shirt+hair.
    const styleCache: AnyObj = {};
    const styledSheet = (sheet: HTMLImageElement, shirt: string, hair: string | null) => {
      if (!sheet.complete || !sheet.naturalWidth) return sheet;
      const k = sheet.src + "|" + shirt + "|" + hair; if (styleCache[k]) return styleCache[k];
      const c = document.createElement("canvas"); c.width = sheet.naturalWidth; c.height = sheet.naturalHeight;
      const x = c.getContext("2d")!; x.imageSmoothingEnabled = false; x.drawImage(sheet, 0, 0);
      x.globalCompositeOperation = "source-atop";
      for (let r = 0; r < 3; r++) {
        x.globalAlpha = 0.55; x.fillStyle = shirt; x.fillRect(0, r * FH + 9, c.width, 7);   // torso/arms
        if (hair) { x.globalAlpha = 0.6; x.fillStyle = hair; x.fillRect(0, r * FH + 2, c.width, 4); } // hair
      }
      x.globalAlpha = 1; styleCache[k] = c; return c;
    };
    const maskCache: AnyObj = {};
    const blackMask = (srcC: HTMLCanvasElement, key: string) => {
      if (maskCache[key]) return maskCache[key];
      const c = document.createElement("canvas"); c.width = srcC.width; c.height = srcC.height;
      const x = c.getContext("2d")!; x.imageSmoothingEnabled = false; x.drawImage(srcC, 0, 0);
      x.globalCompositeOperation = "source-in"; x.fillStyle = "#0a0d14"; x.fillRect(0, 0, c.width, c.height);
      maskCache[key] = c; return c;
    };
    const OUT = [[-1, 0], [1, 0], [0, -1], [0, 1]];

    function resize() {
      const dpr = Math.min(2, devicePixelRatio || 1);
      const rect = wrap!.getBoundingClientRect();
      W = cv!.width = Math.max(320, Math.floor(rect.width * dpr));
      H = cv!.height = Math.max(320, Math.floor(rect.height * dpr));
      ctx!.imageSmoothingEnabled = false;
      // contain-fit: the WHOLE office fits — nothing cut off — as large as the area allows
      ZOOM = Math.max(0.5, Math.min(W / (COLS * TILE), H / (ROWS * TILE)));
      OX = Math.floor((W - COLS * TILE * ZOOM) / 2);
      OY = Math.floor((H - ROWS * TILE * ZOOM) / 2);
    }
    const wx = (t: number) => OX + t * TILE * ZOOM, wy = (t: number) => OY + t * TILE * ZOOM;
    const blit = (im: HTMLImageElement, tx: number, ty: number, wt: number, ht: number) => {
      if (im && im.complete && im.naturalWidth) ctx!.drawImage(im, wx(tx), wy(ty), wt * TILE * ZOOM, ht * TILE * ZOOM);
    };

    // ---- desks (dynamic grid sized to the roster) ----
    const DESKS: AnyObj[] = [];
    function buildDesks(n: number) {
      DESKS.length = 0; const startC = 1, pitchC = 4, perRow = Math.floor((COLS - 2) / pitchC);
      const rys = [1, 3.4, 5.8, 8.2, 10.6]; let i = 0;         // 5 rows × 11 = 55 seats (covers 47 sims)
      for (const ry of rys) for (let c = 0; c < perRow && i < n; c++) {
        const cx = startC + c * pitchC;
        DESKS.push({ tx: cx, ty: ry, sx: (cx + 1.5) * TILE, sy: (ry + 2.2) * TILE }); i++;
      }
      if (!DESKS.length) DESKS.push({ tx: 2, ty: 2, sx: 3.5 * TILE, sy: 4.5 * TILE });
    }

    // ---- furniture / rooms (the lounge band, rows ~15-29) ----
    function drawFurniture(t: number) {
      rug(2, 13.6, 7, 4, "#3a2f4a"); rug(11, 13.6, 8, 4, "#2f3a4a"); rug(21, 13.6, 7, 4, "#3a3550"); rug(30, 13.6, 15, 5, "#283355");
      dancefloor(12, 21, 5, 3, t); gym(2, 20); watercooler(40, 19);
      // greenery filling the gaps
      blit(F.plantL, 43, 13.6, 2, 3); blit(F.plant, 9.5, 13, 1, 1.5); blit(F.cactus, 44, 17.5, 1, 2);
      blit(F.hplant, 20, 12.8, 1, 1.3); blit(F.plant2, 28.5, 13.6, 1, 2); blit(F.pot, 10, 24, 1, 1);
      // wall decor across the top
      blit(F.board, 1, 0, 2, 2); blit(F.paintL, 5, 0, 2, 1.5); blit(F.paintS, 9, 0, 1, 1); blit(F.clock, 12, 0, 1, 1);
      blit(F.paintS2, 16, 0, 1, 1); blit(F.paintL, 21, 0, 2, 1.5); blit(F.hplant, 26, 0, 1, 1.5); blit(F.paintS, 31, 0, 1, 1);
      blit(F.shelf2, 35, 0, 2, 2); blit(F.hplant, 41, 0, 1, 1.5);
      // desks + a PC + a coffee cup on each
      for (const d of DESKS) {
        blit(F.desk, d.tx, d.ty, 3, 2);
        const pcf = [F.pc, F.pc2, F.pc3][Math.floor(t * 3 + d.tx) % 3];
        blit(pcf, d.tx + 1, d.ty - 0.5, 1, 2);
        ctx!.fillStyle = "#caa46a"; ctx!.fillRect(wx(d.tx + 0.2), wy(d.ty + 0.4), 3 * ZOOM, 3 * ZOOM); // coffee
      }
      // LOUNGE (left): sofas + coffee table
      blit(F.sofa, 2, 14.5, 2, 1); blit(F.sofa, 5, 14.5, 2, 1); blit(F.coffee, 3, 16, 2, 2); blit(F.plant2, 8, 14.5, 1, 2);
      drawBathroom(t);                 // WC, bottom-left
      easel(28, 14.5, t);              // someone's painting here
      // CAFETERIA (mid-left): tables, chairs, coffee machine, bin
      blit(F.table, 11, 14.5, 2, 2); blit(F.chair, 11, 16.5, 1, 1); blit(F.chair, 12.5, 16.5, 1, 1);
      blit(F.table, 15, 14.5, 2, 2); blit(F.chair, 15, 16.5, 1, 1); blit(F.chair, 16.5, 16.5, 1, 1);
      blit(F.coffeeM, 18, 13.5, 1, 2); blit(F.bin, 19.5, 16.5, 1, 1);
      // READING NOOK (mid): bookshelves + cushioned chairs
      blit(F.shelf, 21, 13.5, 1, 2); blit(F.shelf2, 23, 13.5, 2, 2); blit(F.cchair, 21, 16.5, 1, 1); blit(F.cchair, 23, 16.5, 1, 1); blit(F.plant, 26, 14.5, 1, 2);
      // GAMING + THEATER (right): big procedural TV + sofas + coffee
      tv(31, 13.5, 7, 3.2, t); blit(F.sofa, 31, 17.5, 2, 1); blit(F.sofa, 34, 17.5, 2, 1); blit(F.sofa, 37, 17.5, 2, 1); blit(F.coffee, 33, 19, 2, 2);
      blit(F.cactus, 39, 16.5, 1, 2); blit(F.plantL, 30, 19, 2, 3);
      // cat zone (center-bottom): tree + bowls
      catTree(22, 23); bowls(21.5, 24.4);
    }
    function tv(tx: number, ty: number, wt: number, ht: number, t: number) {
      const x = wx(tx), y = wy(ty), w = wt * TILE * ZOOM, h = ht * TILE * ZOOM;
      ctx!.fillStyle = "#15171f"; ctx!.fillRect(x - 2, y - 2, w + 4, h + 4);
      const cols = ["#1b3a6a", "#3a1b5a", "#1b5a3a", "#5a3a1b"]; ctx!.fillStyle = cols[Math.floor(t * 1.5) % 4];
      ctx!.fillRect(x, y, w, h); ctx!.globalAlpha = 0.15; ctx!.fillStyle = "#fff";
      ctx!.fillRect(x, y + ((t * 40) % h), w, 2 * ZOOM); ctx!.globalAlpha = 1;
      ctx!.fillStyle = "#2a2f3e"; ctx!.fillRect(x + w / 2 - 3 * ZOOM, y + h, 6 * ZOOM, 3 * ZOOM);
    }
    function catTree(tx: number, ty: number) { const x = wx(tx), y = wy(ty); ctx!.fillStyle = "#8a6a4a";
      ctx!.fillRect(x + 6 * ZOOM, y - 18 * ZOOM, 4 * ZOOM, 20 * ZOOM);
      ctx!.fillStyle = "#b59a78"; ctx!.fillRect(x, y - 22 * ZOOM, 16 * ZOOM, 5 * ZOOM); ctx!.fillRect(x + 2 * ZOOM, y - 2 * ZOOM, 12 * ZOOM, 4 * ZOOM); }
    function bowls(tx: number, ty: number) { const x = wx(tx), y = wy(ty);
      ctx!.fillStyle = "#5aa0d0"; ctx!.fillRect(x, y, 7 * ZOOM, 3 * ZOOM);
      ctx!.fillStyle = "#d08a4a"; ctx!.fillRect(x + 9 * ZOOM, y, 7 * ZOOM, 3 * ZOOM); }
    function toilet(tx: number, ty: number) { const x = wx(tx), y = wy(ty), u = ZOOM;
      ctx!.fillStyle = "#e8edf2"; ctx!.fillRect(x + 2 * u, y - 2 * u, 8 * u, 4 * u);
      ctx!.fillStyle = "#f4f7fa"; ctx!.fillRect(x + 1 * u, y + 2 * u, 10 * u, 6 * u);
      ctx!.fillStyle = "#cfd7e0"; ctx!.fillRect(x + 2 * u, y + 3 * u, 8 * u, 3 * u); }
    function sink(tx: number, ty: number) { const x = wx(tx), y = wy(ty), u = ZOOM;
      ctx!.fillStyle = "#dfe6ee"; ctx!.fillRect(x, y, 9 * u, 5 * u); ctx!.fillStyle = "#aab6c4"; ctx!.fillRect(x + 3 * u, y - 3 * u, 3 * u, 3 * u); }
    function drawBathroom(_t: number) { // tiled WC, bottom-left (cols 1..6, rows 21..25)
      for (let r = 21; r <= 25; r++) for (let c = 1; c <= 6; c++) { ctx!.fillStyle = ((r + c) & 1) ? "#cdd6e0" : "#bcc6d2"; ctx!.fillRect(wx(c), wy(r), TILE * ZOOM, TILE * ZOOM); }
      ctx!.strokeStyle = "rgba(90,110,150,0.5)"; ctx!.lineWidth = 2; ctx!.strokeRect(wx(1), wy(21), 6 * TILE * ZOOM, 5 * TILE * ZOOM);
      toilet(1.6, 22); toilet(4, 22); sink(1.6, 24.4);
      ctx!.fillStyle = "#7aa2ff"; ctx!.font = `${4 * ZOOM}px ui-monospace`; ctx!.textAlign = "left"; ctx!.fillText("WC", wx(1) + 4, wy(21) + 5 * ZOOM); }
    const easelArt = { p: 0 };
    function easel(tx: number, ty: number, _t: number) { const x = wx(tx), y = wy(ty), u = ZOOM;
      ctx!.fillStyle = "#8a6a4a"; ctx!.fillRect(x + 5 * u, y, 2 * u, 18 * u);
      ctx!.fillRect(x, y + 16 * u, 12 * u, 2 * u); ctx!.fillStyle = "#3a2f26"; ctx!.fillRect(x, y - 2 * u, 12 * u, 12 * u);
      ctx!.fillStyle = "#f4efe6"; ctx!.fillRect(x + 1 * u, y - 1 * u, 10 * u, 10 * u);
      const cols = ["#6a4aff", "#ff5a8a", "#4ad0ff", "#ffd24d", "#6be3a0"]; const n = Math.floor(easelArt.p * 18);
      for (let i = 0; i < n; i++) { ctx!.fillStyle = cols[i % cols.length]; ctx!.globalAlpha = 0.8;
        ctx!.fillRect(x + 1 * u + (i % 5) * 2 * u, y - 1 * u + Math.floor(i / 5) * 2.4 * u, 1.8 * u, 1.8 * u); } ctx!.globalAlpha = 1; }
    let trash: AnyObj[] = [];
    const tossTrash = (fromX: number, fromY: number, binX: number, binY: number) => trash.push({ x: fromX, y: fromY, vx: (binX - fromX) / 40, vy: -3, gy: binY, t: 0, col: ["#caa46a", "#9aa3b2", "#d08a4a"][trash.length % 3] });
    const updateTrash = (dt: number) => { trash = trash.filter((p) => { p.t += dt; p.x += p.vx; p.vy += 0.18; p.y += p.vy; return p.y < p.gy && p.t < 4; }); };
    const drawTrash = () => { for (const p of trash) { ctx!.fillStyle = p.col; ctx!.fillRect(OX + p.x * ZOOM, OY + p.y * ZOOM, 2 * ZOOM, 2 * ZOOM); } };
    function rug(tx: number, ty: number, w: number, h: number, col: string) { ctx!.globalAlpha = 0.4; ctx!.fillStyle = col; ctx!.fillRect(wx(tx), wy(ty), w * TILE * ZOOM, h * TILE * ZOOM);
      ctx!.globalAlpha = 1; ctx!.strokeStyle = "rgba(255,255,255,0.1)"; ctx!.lineWidth = 1; ctx!.strokeRect(wx(tx), wy(ty), w * TILE * ZOOM, h * TILE * ZOOM); }
    function dancefloor(tx: number, ty: number, w: number, h: number, t: number) { const cols = ["#ff4d6d", "#ffd24d", "#4ad0ff", "#6be3a0", "#b06acb", "#ff7ad6"];
      for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) { ctx!.globalAlpha = 0.5; ctx!.fillStyle = cols[(Math.floor(t * 3) + r + c) % 6]; ctx!.fillRect(wx(tx + c), wy(ty + r), TILE * ZOOM, TILE * ZOOM); } ctx!.globalAlpha = 1;
      ctx!.fillStyle = "#cdd6f4"; ctx!.beginPath(); ctx!.arc(wx(tx + w / 2), wy(ty) - 6 * ZOOM, 3 * ZOOM, 0, 7); ctx!.fill(); }
    function watercooler(tx: number, ty: number) { const x = wx(tx), y = wy(ty), u = ZOOM; ctx!.fillStyle = "#cfe0ee"; ctx!.fillRect(x + 2 * u, y, 6 * u, 12 * u); ctx!.fillStyle = "#7ec8ff"; ctx!.fillRect(x + 3 * u, y - 5 * u, 4 * u, 5 * u); }
    function gym(tx: number, ty: number) { const x = wx(tx), y = wy(ty), u = ZOOM; ctx!.fillStyle = "#3a3f4e"; ctx!.fillRect(x, y, 18 * u, 3 * u);
      for (let i = 0; i < 3; i++) { ctx!.fillStyle = "#1f242e"; ctx!.fillRect(x + 2 * u + i * 5 * u, y - 2 * u, 4 * u, 2 * u); } ctx!.fillStyle = "#5a4a3a"; ctx!.fillRect(x + 2 * u, y + 6 * u, 12 * u, 3 * u); }

    // ---- agents ----
    let agents: AnyObj[] = [], cats: AnyObj[] = [];
    const SPOTS: AnyObj[] = [];
    function buildSpots() { SPOTS.length = 0; const add = (tx: number, ty: number, kind: string) => SPOTS.push({ x: tx * TILE, y: ty * TILE, kind });
      add(2.7, 15.9, "sofa"); add(5.7, 15.9, "sofa");
      add(11.6, 17, "cafe"); add(15.6, 17, "cafe");
      add(21.6, 17, "read"); add(23.6, 17, "read");
      add(32, 18.5, "game"); add(35, 18.5, "game"); add(38, 18.5, "sofa");
      add(28.5, 16, "paint");
      add(2.2, 23.5, "wc"); add(4.5, 23.5, "wc");
      add(3, 21, "gym"); add(6, 21, "gym");
      add(13, 23, "dance"); add(15, 23, "dance"); add(14, 24, "dance");
      for (let i = 0; i < 6; i++) add(25 + i * 2.6, 25, "floor");
    }
    const SPOTVICE: AnyObj = { paint: "paint", wc: "wc", sofa: "sleep", cafe: "drink", read: "read", game: "game", gym: "workout", dance: "dance", floor: null };

    function buildAgents(list: AnyObj[]) {
      // registry overrides: arrays replace the palettes when present; a `characters`
      // entry pins that sim's look; everything else falls back to the name-hash.
      const shirts = SPRITES.shirts && SPRITES.shirts.length ? SPRITES.shirts : SHIRTS;
      const hairs = SPRITES.hairs && SPRITES.hairs.length ? SPRITES.hairs : HAIRS;
      const styles = SPRITES.styles && SPRITES.styles.length ? SPRITES.styles : STYLES;
      const vices = SPRITES.vices && SPRITES.vices.length ? SPRITES.vices : VICES;
      return list.map((s, idx) => {
        const id = s.sim_id || ("SIM" + idx); const hh = hashi(id);
        const ov = (SPRITES.characters && SPRITES.characters[id]) || {};
        return {
          name: id, label: s.name || id, signal: s.signal_mode || "", symbols: s.symbols || [],
          pnl: Number(s.pnl_pct ?? 0), net: s.net, trades: s.total_trades, winRate: s.win_rate,
          sheetImg: CHARS[(ov.sheet != null ? ov.sheet : hh) % 6],
          shirt: ov.shirt || shirts[hh % shirts.length],
          hair: "hair" in ov ? ov.hair : ((hh >> 2) % 3 ? hairs[(hh >> 1) % hairs.length] : null),
          style: ov.style || styles[hh % styles.length],
          tat: typeof ov.tat === "boolean" ? ov.tat : hh % 3 === 0,
          pierce: typeof ov.pierce === "boolean" ? ov.pierce : hh % 4 === 0,
          vice: ov.vice || vices[hh % vices.length], phase: hh % 100, speed: 13 + (hh % 17),
          x: 0, y: 0, dir: DIR.DOWN, frame: 0, ft: 0, state: "idle", seat: null, spot: null, target: null, targetKind: null, rest: 1 + (hh % 9),
        };
      });
    }
    function placeAgents(open: boolean) {
      if (open) agents.forEach((a, i) => { const d = DESKS[i % DESKS.length]; a.seat = d; a.x = d.sx; a.y = d.sy; a.state = "type"; a.dir = DIR.UP; a.target = null; });
      else agents.forEach((a, i) => { const s = SPOTS[i % SPOTS.length]; a.spot = s; a.x = s.x + ((i % 3) - 1) * 6; a.y = s.y; a.state = "act"; a.dir = DIR.DOWN; a.vice = SPOTVICE[s.kind] || a.vice; a.target = null; a.rest = 3 + Math.random() * 10; });
    }

    function sepa(a: AnyObj) { for (const b of agents) { if (b === a) continue; const dx = a.x - b.x, dy = a.y - b.y, d = Math.hypot(dx, dy); if (d > 0 && d < 10) { a.x += dx / d * (10 - d) * 0.04; a.y += dy / d * (10 - d) * 0.04; } } }
    function updateAgent(a: AnyObj, dt: number, _t: number) {
      a.ft += dt;
      if (a.state === "type") { if (a.ft > 0.3) { a.ft = 0; a.frame = (a.frame + 1) % 2; } return; }
      if (a.state === "act") { a.rest -= dt; a.frame = 0; sepa(a);
        if (a.vice === "paint") { easelArt.p += dt * 0.04; if (easelArt.p >= 1) easelArt.p = 0; a.dir = DIR.UP; }
        if (a.rest <= 0) {
          if (Math.random() < 0.5) { a.target = { x: (2 + Math.random() * 42) * TILE, y: (13.5 + Math.random() * 11.5) * TILE }; a.targetKind = null; }
          else { const s = SPOTS[(Math.random() * SPOTS.length) | 0]; a.spot = s; a.target = { x: s.x, y: s.y }; a.targetKind = s.kind; }
          if (a.targetKind === null && Math.random() < 0.5) a.vice = VICES[(Math.random() * VICES.length) | 0];
          a.state = "walk";
        }
        return; }
      // walk
      if (!a.target) { a.state = "act"; a.rest = 6 + Math.random() * 16; return; }
      const dx = a.target.x - a.x, dy = a.target.y - a.y, dist = Math.hypot(dx, dy);
      if (dist < 2) { a.state = "act"; a.rest = 7 + Math.random() * 18; a.dir = DIR.DOWN; a.frame = 0; a.target = null;
        if (a.targetKind && SPOTVICE[a.targetKind]) a.vice = SPOTVICE[a.targetKind]; return; }
      const sp = a.speed * dt; a.x += dx / dist * sp; a.y += dy / dist * sp; sepa(a);
      a.dir = Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? DIR.RIGHT : DIR.LEFT) : (dy > 0 ? DIR.DOWN : DIR.UP);
      if (a.ft > 0.15) { a.ft = 0; a.frame = 1 + (a.frame % 6); }
    }

    function drawAgent(a: AnyObj, t: number) {
      const row = ROW_FOR[a.dir], fl = flipped(a.dir);
      const col = a.state === "walk" ? a.frame : a.state === "type" ? a.frame : 0;
      const sx = col * FW, sy = row * FH;
      const px = Math.round(OX + (a.x - FW / 2) * ZOOM); let py = Math.round(OY + (a.y - FH) * ZOOM);
      const tt = performance.now() / 1000;
      if (a.state === "act") { if (a.vice === "dance") py -= Math.round(Math.abs(Math.sin(tt * 8 + a.phase)) * 5 * ZOOM); else if (a.vice === "workout") py += Math.round(Math.abs(Math.sin(tt * 5 + a.phase)) * 3 * ZOOM); }
      const sheet = styledSheet(a.sheetImg, a.shirt, a.hair);
      const mask = sheet !== a.sheetImg ? blackMask(sheet as HTMLCanvasElement, a.sheetImg.src + "|" + a.shirt + "|" + a.hair + "|m") : null;
      if (a.sheetImg.complete && a.sheetImg.naturalWidth) {
        ctx!.save();
        if (fl) { ctx!.translate(px + FW * ZOOM, py); ctx!.scale(-1, 1);
          if (mask) for (const o of OUT) ctx!.drawImage(mask, sx, sy, FW, FH, o[0] * ZOOM, o[1] * ZOOM, FW * ZOOM, FH * ZOOM);
          ctx!.drawImage(sheet, sx, sy, FW, FH, 0, 0, FW * ZOOM, FH * ZOOM);
        } else {
          if (mask) for (const o of OUT) ctx!.drawImage(mask, sx, sy, FW, FH, px + o[0] * ZOOM, py + o[1] * ZOOM, FW * ZOOM, FH * ZOOM);
          ctx!.drawImage(sheet, sx, sy, FW, FH, px, py, FW * ZOOM, FH * ZOOM);
        }
        ctx!.restore();
      }
      styleFlair(a, px, py);
      ctx!.fillStyle = "#dfe7ff"; ctx!.font = `${Math.max(8, 3.2 * ZOOM)}px ui-monospace`; ctx!.textAlign = "center";
      ctx!.fillText(a.name, OX + a.x * ZOOM, py - 4);
      if (a.state === "type") { if (Math.sin(t * 0.5 + a.phase) > 0.3) bubble(OX + a.x * ZOOM, py, thoughtFor(a), "#9fe0ff"); }
      else if (a.state === "act") actBubble(a, t, px, py);
    }
    function styleFlair(a: AnyObj, px: number, py: number) { const u = ZOOM;
      if (a.style === "punk") { ctx!.fillStyle = "#ff4d6d"; ctx!.fillRect(px + 7 * u, py + 1 * u, 2 * u, 3 * u); }
      if (a.style === "goth") { ctx!.fillStyle = "#15131c"; ctx!.fillRect(px + 4 * u, py + 2 * u, 8 * u, 3 * u); ctx!.fillStyle = "#b06acb"; ctx!.fillRect(px + 4 * u, py + 8 * u, 1 * u, 1 * u); }
      if (a.style === "cosplay") { ctx!.fillStyle = "#ffd24d"; ctx!.fillRect(px + 4 * u, py + 1 * u, 1.5 * u, 2 * u); ctx!.fillRect(px + 10 * u, py + 1 * u, 1.5 * u, 2 * u); }
      if (a.tat) { ctx!.fillStyle = "rgba(40,60,90,0.8)"; ctx!.fillRect(px + 2 * u, py + 10 * u, 1 * u, 3 * u); }
      if (a.pierce) { ctx!.fillStyle = "#ffe06b"; ctx!.fillRect(px + 11 * u, py + 6 * u, 1 * u, 1 * u); }
    }
    const DRINKS = [["🍺 beer", "#e8b84a"], ["🥃 rum", "#c97b3a"], ["🍹 tequila", "#7be0a0"]];
    function bubble(cx: number, topY: number, txt: string, col: string) { ctx!.font = `${Math.max(9, 3.6 * ZOOM)}px ui-monospace`; const w = ctx!.measureText(txt).width + 10;
      ctx!.fillStyle = "rgba(12,17,33,0.9)"; ctx!.strokeStyle = "rgba(122,142,210,0.35)"; ctx!.lineWidth = 1;
      ctx!.beginPath(); (ctx!.roundRect ? ctx!.roundRect(cx - w / 2, topY - 22, w, 17, 6) : ctx!.rect(cx - w / 2, topY - 22, w, 17)); ctx!.fill(); ctx!.stroke();
      ctx!.fillStyle = col || "#cdd6f4"; ctx!.textAlign = "center"; ctx!.fillText(txt, cx, topY - 10); }
    function actBubble(a: AnyObj, t: number, px: number, py: number) { const cx = OX + a.x * ZOOM, top = py;
      const smoke = (col: string) => { for (let i = 0; i < 4; i++) { const pY = (t * 18 + i * 8) % 24; ctx!.globalAlpha = Math.max(0, 0.4 - pY / 60); ctx!.fillStyle = col; ctx!.beginPath(); ctx!.arc(px + 12 * ZOOM, py - pY * ZOOM * 0.4, 2.2 * ZOOM, 0, 7); ctx!.fill(); } ctx!.globalAlpha = 1; };
      switch (a.vice) {
        case "read": if (Math.sin(t * 0.4 + a.phase) > 0.2) bubble(cx, top, "📖", "#cdd6f4"); break;
        case "phone": if (Math.sin(t * 0.5 + a.phase) > 0.2) bubble(cx, top, ["📱 hey", "📱 ya", "📱 lol"][Math.floor(t * 0.3 + a.phase) % 3], "#9fe0ff"); break;
        case "sleep": if (Math.sin(t * 0.4 + a.phase) > 0.4) bubble(cx, top, "💤", "#9aa3c0"); break;
        case "game": if (Math.sin(t * 0.6 + a.phase) > 0.4) bubble(cx, top, ["ggs", "clutch!", "rematch"][hashi(a.name) % 3], "#9fe0ff"); break;
        case "weed": smoke("#8cff9c"); if (Math.sin(t * 0.7 + a.phase) > 0.6) bubble(cx, top, "woah ✦", "#8cff9c"); break;
        case "bong": smoke("#8cff9c"); if (Math.sin(t * 0.6 + a.phase) > 0.5) bubble(cx, top, "🍃 rip", "#8cff9c"); break;
        case "cig": smoke("#d6dae4"); break;
        case "drink": { const d = DRINKS[hashi(a.name) % 3]; if (Math.sin(t * 1.4 + a.phase) > 0.5) bubble(cx, top, d[0], d[1]); break; }
        case "banter": if (Math.sin(t * 0.5 + a.phase) > 0.4) bubble(cx, top, ["lol", "fr", "bet", "same"][Math.floor(t * 0.3 + a.phase) % 4], "#cdd6f4"); break;
        case "flirt": ctx!.globalAlpha = 0.6; ctx!.fillStyle = "#ff7a93"; ctx!.font = `${5 * ZOOM}px serif`; ctx!.textAlign = "center"; ctx!.fillText("♥", cx + Math.sin(t * 2) * 6, top - 14 - ((t * 8 + a.phase) % 16)); ctx!.globalAlpha = 1; break;
        case "paint": if (Math.sin(t * 0.6 + a.phase) > 0.3) bubble(cx, top, "🎨", "#ffd24d"); break;
        case "gum": { const r = (1 + Math.abs(Math.sin(t * 1.5 + a.phase)) * 4) * ZOOM; ctx!.fillStyle = "#ff9ec4"; ctx!.beginPath(); ctx!.arc(px + 13 * ZOOM, py + 7 * ZOOM, r, 0, 7); ctx!.fill(); break; }
        case "workout": if (Math.sin(t * 0.6 + a.phase) > 0.3) bubble(cx, top, "💪", "#ffcaa0"); break;
        case "dance": if (Math.sin(t * 0.7 + a.phase) > 0.2) bubble(cx, top, ["🎵", "♪", "🪩"][Math.floor(t * 0.5 + a.phase) % 3], "#ff7ad6"); break;
        case "wc": break;
        default: if (Math.sin(t * 0.4 + a.phase) > 0.6) { ctx!.fillStyle = "#9aa3c0"; ctx!.font = `${4 * ZOOM}px ui-monospace`; ctx!.textAlign = "center"; ctx!.fillText("~", cx, top - 14); }
      }
    }

    // ---- cats ----
    function makeCats() { const nm = ["Schrödinger", "Mochi", "Pixel"]; cats = [0, 1, 2].map((i) => ({ x: (16 + i * 9) * TILE, y: 23 * TILE, tx: (16 + i * 9) * TILE, ty: 23 * TILE, col: ["#d9a066", "#3a3a44", "#e8e8e8"][i], name: nm[i], rest: Math.random() * 5, t: 0 })); }
    function updateCat(c: AnyObj, dt: number) { c.t += dt; c.rest -= dt;
      if (c.rest <= 0) { c.tx = (3 + Math.random() * 40) * TILE; c.ty = (13.5 + Math.random() * 11) * TILE; c.rest = 4 + Math.random() * 8; }
      const dx = c.tx - c.x, dy = c.ty - c.y, d = Math.hypot(dx, dy); if (d > 1) { c.x += dx / d * Math.min(d, 14 * dt); c.y += dy / d * Math.min(d, 14 * dt); } c.moving = d > 1; }
    function drawCat(c: AnyObj) { const u = ZOOM, x = Math.round(OX + c.x * ZOOM), y = Math.round(OY + c.y * ZOOM);
      ctx!.fillStyle = c.col; ctx!.fillRect(x - 4 * u, y - 3 * u, 8 * u, 4 * u);
      const hx = x + 1.5 * u, hy = y - 8 * u; ctx!.fillRect(hx, hy, 5 * u, 5 * u);
      ctx!.beginPath(); ctx!.moveTo(hx, hy); ctx!.lineTo(hx + 0.6 * u, hy - 2.4 * u); ctx!.lineTo(hx + 2 * u, hy); ctx!.closePath(); ctx!.fill();
      ctx!.beginPath(); ctx!.moveTo(hx + 3 * u, hy); ctx!.lineTo(hx + 4.4 * u, hy - 2.4 * u); ctx!.lineTo(hx + 5 * u, hy); ctx!.closePath(); ctx!.fill();
      ctx!.fillRect(x - 5 * u, y - 6 * u - (c.moving ? Math.sin(c.t * 8) * u : 0), 1.4 * u, 5 * u);
      ctx!.fillStyle = "#d8f06a"; ctx!.fillRect(hx + 1 * u, hy + 2 * u, 1.4 * u, 1.4 * u); ctx!.fillRect(hx + 3 * u, hy + 2 * u, 1.4 * u, 1.4 * u);
      ctx!.fillStyle = "#101418"; ctx!.fillRect(hx + 1.5 * u, hy + 2.2 * u, 0.6 * u, 1 * u); ctx!.fillRect(hx + 3.5 * u, hy + 2.2 * u, 0.6 * u, 1 * u);
      ctx!.fillStyle = "#ff9ec4"; ctx!.fillRect(hx + 2.2 * u, hy + 3.6 * u, 1 * u, 0.8 * u);
      ctx!.strokeStyle = "rgba(225,228,236,0.55)"; ctx!.lineWidth = 1; ctx!.beginPath();
      ctx!.moveTo(hx + 1 * u, hy + 4 * u); ctx!.lineTo(hx - 1.6 * u, hy + 3.4 * u); ctx!.moveTo(hx + 4 * u, hy + 4 * u); ctx!.lineTo(hx + 6.6 * u, hy + 3.4 * u); ctx!.stroke();
      ctx!.fillStyle = "#cbb8ff"; ctx!.font = `${Math.max(7, 3 * u)}px ui-monospace`; ctx!.textAlign = "center"; ctx!.fillText("🐱 " + c.name, x, hy - 4 * u); }

    // ---- market clock (ET) ----
    function marketOpen() { // CME Globex: Sun 18:00 ET → Fri 17:00 ET, daily 17:00-18:00 ET halt
      const et = new Date(new Date().toLocaleString("en-US", { timeZone: "America/New_York" }));
      const day = et.getDay(), h = et.getHours();
      if (day === 6) return false;            // Saturday closed
      if (day === 0) return h >= 18;          // Sunday opens 6pm ET
      if (day === 5) return h < 17;           // Friday closes 5pm ET
      return h !== 17;                        // Mon–Thu open except the maintenance hour
    }
    let lastOpen: boolean | null = null;

    // ---- roster (re)build from sims ----
    function rebuild() {
      const list = simsRef.current; if (!list.length) return;
      buildDesks(list.length);
      agents = buildAgents(list); makeCats();
      lastOpen = marketOpen(); placeAgents(lastOpen);
      if (subEl) subEl.textContent = `${list.length} strategies · globex ${lastOpen ? "OPEN — at their desks" : "closed — off the clock"} · 🐱 x3`;
    }
    rebuildRef.current = rebuild;

    // ---- loop ----
    let last = 0, trashTimer = 4, raf = 0;
    function frame(ts: number) {
      raf = requestAnimationFrame(frame);
      if (document.hidden) { last = ts; return; }
      const dt = Math.min(0.05, (ts - last) / 1000 || 0); last = ts; const t = ts / 1000;
      const open = marketOpen();
      if (open !== lastOpen && agents.length) { lastOpen = open; placeAgents(open);
        if (subEl) subEl.textContent = `${agents.length} strategies · globex ${open ? "OPEN — at their desks" : "closed — off the clock"} · 🐱 x3`; }
      ctx!.clearRect(0, 0, W, H);
      if (FLOOR.complete && FLOOR.naturalWidth) for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) blit(FLOOR, c, r, 1, 1);
      ctx!.fillStyle = "rgba(180,200,255,0.4)"; ctx!.font = `${5 * ZOOM}px ui-monospace`; ctx!.textAlign = "left";
      ctx!.fillText("TRADING FLOOR", OX + 6, wy(0.7)); ctx!.fillText("LOUNGE · CAFETERIA · READING · GAMING · GYM · WC", OX + 6, wy(13.2));
      drawFurniture(t);
      for (const a of agents) updateAgent(a, dt, t);
      for (const c of cats) updateCat(c, dt);
      trashTimer -= dt; if (trashTimer <= 0) { trashTimer = 3 + Math.random() * 6;
        const eaters = agents.filter((a) => a.state === "act" && (a.vice === "drink" || a.vice === "banter"));
        if (eaters.length) { const a = eaters[(Math.random() * eaters.length) | 0]; tossTrash(a.x, a.y - 12, 19.5 * TILE, 16.5 * TILE); } }
      updateTrash(dt);
      const order = [...agents].sort((p, q) => p.y - q.y); for (const a of order) drawAgent(a, t);
      for (const c of cats) drawCat(c);
      drawTrash();
    }

    // ---- hover tooltip ----
    function hit(mx: number, my: number) { const dpr = Math.min(2, devicePixelRatio || 1); mx *= dpr; my *= dpr; let best: AnyObj | null = null, bd = 1e9;
      for (const a of agents) { const px = OX + a.x * ZOOM, py = OY + (a.y - 16) * ZOOM; const d = (px - mx) ** 2 + (py - my) ** 2; if (d < bd) { bd = d; best = a; } }
      return bd < (26 * ZOOM) ** 2 ? best : null; }
    function onMove(e: MouseEvent) { const rect = cv!.getBoundingClientRect(); const a = hit(e.clientX - rect.left, e.clientY - rect.top);
      cv!.style.cursor = a ? "pointer" : "default";
      if (!a || !tipEl) { if (tipEl) tipEl.style.display = "none"; return; }
      tipEl.style.display = "block"; tipEl.style.left = e.clientX + 14 + "px"; tipEl.style.top = e.clientY + 14 + "px";
      const st = lastOpen ? "trading · " + (a.signal || "live") : "off the clock · " + a.vice;
      const fl = a.style !== "none" ? " · " + a.style : "";
      // P&L shows ONLY when this setup actually traded (made/lost real money)
      let statLine;
      if (a.trades != null && a.trades > 0) {
        const net = (a.net >= 0 ? "+$" : "-$") + Math.abs(Math.round(a.net)).toLocaleString();
        const netCol = (a.net || 0) >= 0 ? "#6be3a0" : "#ff7a93";
        const wr = a.winRate != null ? Math.round(a.winRate) + "% WR" : "—";
        const avg = a.net / a.trades;
        const avgTxt = (avg >= 0 ? "+$" : "-$") + Math.abs(Math.round(avg)).toLocaleString();
        statLine = `P&L <b style="color:${netCol}">${net}</b> · ${wr} · ${a.trades} trades`
          + `<br><span style="color:#9aa3c0">avg ${avgTxt} / trade</span>`;
      } else {
        statLine = `<span style="color:#9aa3c0">untested — no trades yet</span>`;
      }
      // header mirrors the options desk: friendly name + the strategy enum tag
      tipEl.innerHTML = `<b>${a.label}</b> <span style="color:#7f8bbf;font-size:11px">${a.name}</span>${fl}`
        + `<br><span style="color:#9aa3c0">${(a.symbols || []).slice(0, 4).join(" ")}</span>`
        + `<br>${statLine}<br>${st}`;
    }

    // ---- boot ----
    resize(); buildSpots();
    // sprite registry — like HQ, the first roster build waits for the registry so
    // there's no default-look flash. .finally guarantees exactly one boot build even
    // on 404/bad JSON (defaults), and the rebuildRef guard (nulled in cleanup) skips
    // it if the tab unmounted mid-fetch.
    fetch("/assets/sprites.json").then((r) => (r.ok ? r.json() : {})).then((s) => { SPRITES = s || {}; }).catch(() => {}).finally(() => rebuildRef.current?.());
    const ro = new ResizeObserver(() => resize()); ro.observe(wrap);
    addEventListener("resize", resize);
    function onClick(e: MouseEvent) { const rect = cv!.getBoundingClientRect(); const a = hit(e.clientX - rect.left, e.clientY - rect.top);
      if (!a) return; if (tipEl) tipEl.style.display = "none";
      const s = simsRef.current.find((x: AnyObj) => (x.sim_id || "") === a.name);
      setSel(s ? { ...s } : { sim_id: a.name, name: a.label, signal_mode: a.signal, symbols: a.symbols });
    }
    cv.addEventListener("mousemove", onMove);
    cv.addEventListener("click", onClick);
    cv.addEventListener("mouseleave", () => { if (tipEl) tipEl.style.display = "none"; });
    raf = requestAnimationFrame(frame);

    return () => { cancelAnimationFrame(raf); ro.disconnect(); removeEventListener("resize", resize);
      cv.removeEventListener("mousemove", onMove); cv.removeEventListener("click", onClick); rebuildRef.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <div className="text-sm text-ink-soft">The Lounge — {sims.length} strategies on the floor</div>
        <div ref={subRef} className="text-[11px] text-ink-mute">loading the floor…</div>
      </div>
      <div className="card overflow-hidden p-0">
        <div ref={wrapRef} style={{ width: "100%", height: "calc(100vh - 150px)", minHeight: 420, position: "relative", background: "#070b18" }}>
          <canvas ref={canvasRef} style={{ imageRendering: "pixelated", width: "100%", height: "100%", display: "block" }} />
        </div>
      </div>
      {/* tooltip lives OUTSIDE the .card — a backdrop-filter ancestor would make
          it the containing block for position:fixed and offset it from the cursor */}
      <div ref={tipRef} style={{ position: "fixed", pointerEvents: "none", display: "none", maxWidth: 300, zIndex: 50,
        background: "rgba(12,17,33,0.92)", border: "1px solid rgba(122,142,210,0.18)", borderRadius: 10,
        padding: "9px 12px", fontSize: 12, lineHeight: 1.5, color: "#cdd6f4", boxShadow: "0 10px 30px rgba(0,0,0,0.5)" }} />
      {sel && <SimDetail sim={sel} onClose={() => setSel(null)} />}
    </div>
  );
}

/* ---- detail modal (opened by clicking a character) — PolyEdge sim-modal style ---- */
const fmtUsd = (v: any) => (v == null || !isFinite(Number(v))) ? "—" : (Number(v) < 0 ? "-$" : "$") + Math.abs(Number(v)).toLocaleString(undefined, { maximumFractionDigits: 2 });
const fmtPct = (v: any) => (v == null || !isFinite(Number(v))) ? "—" : (Number(v) >= 0 ? "+" : "") + Number(v).toFixed(1) + "%";
const pcol = (v: any) => (Number(v) || 0) >= 0 ? "#6be3a0" : "#ff7a93";
const tshort = (s: any) => String(s || "").replace("T", " ").slice(5, 16);

function Spark({ pts }: { pts: number[] }) {
  if (!pts.length) return <div style={{ color: "#9aa3c0", fontSize: 12, padding: "12px 0" }}>no closed trades yet — the curve appears once real P&L is booked</div>;
  const W = 640, H = 70, min = Math.min(0, ...pts), max = Math.max(0, ...pts), span = max - min || 1;
  const xy = pts.map((v, i) => ((i / Math.max(1, pts.length - 1)) * W) + "," + (H - ((v - min) / span) * H)).join(" ");
  const lastCol = pts[pts.length - 1] >= 0 ? "#6be3a0" : "#ff7a93";
  const zeroY = H - ((0 - min) / span) * H;
  return (
    <svg viewBox={"0 0 " + W + " " + H} preserveAspectRatio="none" style={{ width: "100%", height: 70, display: "block" }}>
      <line x1="0" y1={zeroY} x2={W} y2={zeroY} stroke="rgba(122,142,210,0.25)" strokeDasharray="3 4" />
      <polyline points={xy} fill="none" stroke={lastCol} strokeWidth="2" />
    </svg>
  );
}

function Stat({ k, v, c }: any) {
  return (
    <div style={{ background: "rgba(122,142,210,0.07)", border: "1px solid rgba(122,142,210,0.14)", borderRadius: 10, padding: "8px 10px" }}>
      <div style={{ fontSize: 10, color: "#9aa3c0", textTransform: "uppercase", letterSpacing: 0.5 }}>{k}</div>
      <div style={{ fontSize: 15, fontWeight: 700, color: c || "#cdd6f4" }}>{v}</div>
    </div>
  );
}

function Chip({ active, onClick, children, col }: any) {
  return (
    <button onClick={onClick} style={{ cursor: "pointer", fontSize: 11, padding: "3px 10px", borderRadius: 999,
      border: "1px solid " + (active ? (col || "#7aa2ff") : "rgba(122,142,210,0.25)"),
      background: active ? "rgba(122,162,255,0.15)" : "transparent", color: active ? (col || "#cdd6f4") : "#9aa3c0" }}>{children}</button>
  );
}

function SimDetail({ sim, onClose }: { sim: AnyObj; onClose: () => void }) {
  const [tab, setTab] = useState("overview");
  const [filter, setFilter] = useState("all");
  const [rows, setRows] = useState<AnyObj[] | null>(null);
  useEffect(() => {
    let alive = true;
    fetch("/api/trades/recent?limit=2000").then((r) => r.json()).then((d) => {
      if (!alive) return;
      const ts: AnyObj[] = Array.isArray(d) ? d : (d?.trades ?? []);
      setRows(ts.filter((t) => t.signal_mode === sim.sim_id));
    }).catch(() => { if (alive) setRows([]); });
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    addEventListener("keydown", esc);
    return () => { alive = false; removeEventListener("keydown", esc); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sim.sim_id]);
  const all = rows ?? [];
  const pnl = (t: AnyObj) => Number(t.realized_pnl_dollars ?? 0);
  const closed = all.filter((t) => t.exit_price != null);
  const openN = all.length - closed.length;
  const wins = closed.filter((t) => pnl(t) > 0);
  const net = closed.reduce((s, t) => s + pnl(t), 0);
  const grossW = wins.reduce((s, t) => s + pnl(t), 0);
  const grossL = Math.abs(closed.filter((t) => pnl(t) <= 0).reduce((s, t) => s + pnl(t), 0));
  const pf = grossL > 0 ? (grossW / grossL).toFixed(2) : (wins.length ? "∞" : "—");
  const best = closed.length ? Math.max(...closed.map(pnl)) : null;
  const worst = closed.length ? Math.min(...closed.map(pnl)) : null;
  const byInst: AnyObj = {};
  for (const t of closed) { const k = t.instrument || "?"; byInst[k] = (byInst[k] || 0) + pnl(t); }
  const shown = all.filter((t) =>
    filter === "all" ? true :
    filter === "open" ? t.exit_price == null :
    filter === "won" ? (t.exit_price != null && pnl(t) > 0) :
    (t.exit_price != null && pnl(t) <= 0));
  const curve = useMemo(() => { let s = 0; return [...closed].reverse().map((t) => (s += pnl(t))); }, [rows]); // oldest -> newest
  return (
    <div onClick={onClose} style={{ position: "fixed", inset: 0, zIndex: 60, background: "rgba(4,7,16,0.65)", display: "flex", alignItems: "center", justifyContent: "center" }}>
      <div onClick={(e) => e.stopPropagation()} style={{ width: "min(760px, 94vw)", maxHeight: "86vh", overflowY: "auto",
        background: "rgba(12,17,33,0.97)", border: "1px solid rgba(122,142,210,0.25)", borderRadius: 14, padding: 18,
        color: "#cdd6f4", boxShadow: "0 18px 60px rgba(0,0,0,0.6)", fontSize: 13 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 6 }}>
          <div>
            <span style={{ fontSize: 17, fontWeight: 800 }}>{sim.name}</span>
            <span style={{ color: "#9aa3c0", marginLeft: 8 }}>{sim.sim_id}</span>
          </div>
          <button onClick={onClose} style={{ cursor: "pointer", background: "transparent", border: "none", color: "#9aa3c0", fontSize: 18 }}>✕</button>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 12, fontSize: 11, color: "#9aa3c0" }}>
          <span>{(sim.symbols || []).join(" ")}</span><span>·</span>
          <span>shared eval account — P&L counts only this setup's closed trades</span>
        </div>
        <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
          <Chip active={tab === "overview"} onClick={() => setTab("overview")}>Overview</Chip>
          <Chip active={tab === "trades"} onClick={() => setTab("trades")}>Trades ({all.length})</Chip>
        </div>
        {tab === "overview" && (
          <div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(112px, 1fr))", gap: 8, marginBottom: 12 }}>
              <Stat k="Net P&L" v={fmtUsd(net)} c={pcol(net)} />
              <Stat k="Closed" v={closed.length} />
              <Stat k="Win rate" v={closed.length ? Math.round((100 * wins.length) / closed.length) + "%" : "—"} />
              <Stat k="Profit factor" v={pf} />
              <Stat k="Avg win" v={fmtUsd(wins.length ? grossW / wins.length : null)} c="#6be3a0" />
              <Stat k="Avg loss" v={fmtUsd(closed.length - wins.length ? -grossL / (closed.length - wins.length) : null)} c="#ff7a93" />
              <Stat k="Best" v={fmtUsd(best)} c="#6be3a0" />
              <Stat k="Worst" v={fmtUsd(worst)} c="#ff7a93" />
              <Stat k="Open now" v={openN} />
              {Object.entries(byInst).map(([k, v]: any) => (
                <Stat key={k} k={k + " net"} v={fmtUsd(v)} c={pcol(v)} />
              ))}
            </div>
            <div style={{ fontSize: 10, color: "#9aa3c0", textTransform: "uppercase", letterSpacing: 0.5, marginBottom: 4 }}>Cumulative realized P&L (closed trades)</div>
            <Spark pts={curve} />
          </div>
        )}
        {tab === "trades" && (
          <div>
            <div style={{ display: "flex", gap: 6, marginBottom: 10 }}>
              <Chip active={filter === "all"} onClick={() => setFilter("all")}>all ({all.length})</Chip>
              <Chip active={filter === "won"} col="#6be3a0" onClick={() => setFilter("won")}>won ({wins.length})</Chip>
              <Chip active={filter === "lost"} col="#ff7a93" onClick={() => setFilter("lost")}>lost ({closed.length - wins.length})</Chip>
              <Chip active={filter === "open"} col="#9fe0ff" onClick={() => setFilter("open")}>open ({openN})</Chip>
            </div>
            {rows == null ? <div style={{ color: "#9aa3c0" }}>loading…</div> :
             !shown.length ? <div style={{ color: "#9aa3c0" }}>no trades {filter !== "all" ? "in this filter" : "yet for this setup"}</div> : (
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontFamily: "ui-monospace, monospace" }}>
                <thead><tr style={{ color: "#9aa3c0", textAlign: "left" }}>
                  <th style={{ padding: "4px 6px" }}>time</th><th>inst</th><th>dir</th><th>qty</th><th>entry→exit</th>
                  <th style={{ textAlign: "right" }}>P&L</th><th style={{ textAlign: "right" }}>R:R</th><th>exit</th>
                </tr></thead>
                <tbody>
                  {shown.slice(0, 150).map((t, i) => (
                    <tr key={i} style={{ borderTop: "1px solid rgba(122,142,210,0.12)" }}>
                      <td style={{ padding: "4px 6px", whiteSpace: "nowrap", color: "#9aa3c0" }}>{tshort(t.exit_time || t.entry_time)}</td>
                      <td>{t.instrument}</td>
                      <td style={{ color: String(t.direction).toUpperCase() === "LONG" ? "#6be3a0" : "#ff7a93" }}>{t.direction}</td>
                      <td>{t.qty}</td>
                      <td style={{ whiteSpace: "nowrap" }}>{t.entry_price ?? "—"} → {t.exit_price ?? "open"}</td>
                      <td style={{ textAlign: "right", color: pcol(t.realized_pnl_dollars), fontWeight: 700 }}>{t.exit_price == null ? "…" : fmtUsd(t.realized_pnl_dollars)}</td>
                      <td style={{ textAlign: "right", color: "#9aa3c0" }}>{t.risk_reward != null ? Number(t.risk_reward).toFixed(1) : "—"}</td>
                      <td style={{ color: "#9aa3c0", maxWidth: 150, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{t.exit_reason || ""}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

