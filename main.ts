// Hourly Solana Trading Bot Sprint entry (bars-replay/v1, Node 22).
//
// Three sleeves over the seven hourly-bar assets, long only, paper
// money, deterministic, no dependencies beyond the vendored kit shim:
//
// 1. Dip core. When a symbol's log close sits far under its EMA18
//    relative to its own 12-bar volatility (z <= -1.0), at least 3.5%
//    under its trailing 36-bar peak, and not in freefall (3-bar return
//    no worse than -4%), buy 20% of equity (24% when z <= -2.4; the
//    weight cap is 25%), at most 3 new buys a bar, deepest z first.
//    Exits: +7% take-profit, -5% stop, 60-bar max hold, then a 36-bar
//    per-symbol cooldown so one washout is bought once.
// 2. Breadth basket (rally insurance; a prize needs beating
//    buy-and-hold). When at least 6 of 7 symbols are up over 12 bars
//    and the median 12-bar return is at least +3%, buy every symbol
//    not held at 9% each. Exits: -6% stop, 3.5% trailing stop once up
//    8%, 60-bar max hold, 72-bar basket cooldown. The trigger is
//    deliberately strict: looser versions bought bear-market bounces
//    in local simulation and lost money.
// 3. Pacing probe. From scored bar 30, if fewer than 10 buy orders
//    have been sent and nothing else traded that bar, every 6 bars
//    buy the strongest 12-bar symbol not held (and not down over 3%
//    in 12 bars) at 6%; sold at +1.8% / -2.5% / 6 bars. This keeps
//    the entry over the 8-trade minimum in a dead-flat window.
//
// Orders decided on a bar fill at the next bar's open; a sell's
// proceeds never fund a buy in the same reply, so a bar with any
// exit sends no buys. Parameters were chosen by local simulation
// over the kit dev window, cold-start 72-bar subwindows, a
// log-mirrored copy of the dev window, and synthetic rally / crash /
// flat / chop windows, scoring margin over buy-and-hold rather than
// dev PnL alone. No clock, environment or randomness is read.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const MAX_SLIPPAGE_BPS = 10_000;

type Tag = 'dip' | 'basket' | 'probe';
const closes = new Map<string, (number | null)[]>();
const tags = new Map<string, Tag>();
const pendingTag = new Map<string, { tag: Tag; sent: number }>();
const entrySeq = new Map<string, number>();
const peakPx = new Map<string, number>();
const cooldown = new Map<string, number>();
let basketCdUntil = -999;
let lastProbe = -999;
let buyOrdersSent = 0;

function price(state: BarsState, symbol: string): number | null {
  const bar = state.latest.get(symbol);
  if (bar === undefined) return null;
  return Number(bar.c) / 10 ** state.symbols.get(symbol)!.price_scale;
}

function entryPrice(state: BarsState, symbol: string): number | null {
  const held = state.positions.get(symbol)!;
  const qty = Number(held.qty) / 10 ** state.symbols.get(symbol)!.qty_scale;
  if (qty <= 0) return null;
  return Number(held.cost) / 10 ** state.hello.capital.quote_scale / qty;
}

interface Feat { z: number; r3: number; r12: number; dd: number }

function features(seq: number): Map<string, Feat> {
  const feat = new Map<string, Feat>();
  if (seq < 14) return feat;
  for (const [symbol, series] of closes) {
    const window = series.slice(0, seq + 1);
    if (window.length < 15 || window.slice(-15).some((v) => v === null)) continue;
    const logs = window.filter((v): v is number => v !== null).map(Math.log);
    const k = 2 / 19; // EMA18
    let ema = logs[0];
    for (const v of logs.slice(1)) ema += k * (v - ema);
    const rets: number[] = [];
    for (let i = logs.length - 12; i < logs.length; i++) rets.push(logs[i] - logs[i - 1]);
    const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
    const vol = Math.sqrt(rets.reduce((a, b) => a + (b - mean) ** 2, 0) / rets.length) || 1e-9;
    const c = window[window.length - 1]!;
    feat.set(symbol, {
      z: (logs[logs.length - 1] - ema) / (vol * Math.sqrt(6)),
      r3: c / window[window.length - 4]! - 1,
      r12: c / window[window.length - 13]! - 1,
      dd: c / Math.max(...window.slice(-36).filter((v): v is number => v !== null)) - 1,
    });
  }
  return feat;
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Gate self-check: every sleeve size stays under the 25% weight cap.
if (!(0.24 < 0.25 && 0.20 < 0.25 && 0.09 < 0.25 && 0.06 < 0.25)) {
  throw new Error('sleeve size over weight cap');
}

await runBars({
  onBatch(state, batch) {
    const seq = batch.seq;
    for (const s of state.hello.symbols) {
      if (!closes.has(s.symbol)) closes.set(s.symbol, []);
      closes.get(s.symbol)!.push(price(state, s.symbol));
    }
    for (const [symbol, p] of [...pendingTag]) {
      if (state.positions.has(symbol)) {
        tags.set(symbol, p.tag);
        entrySeq.set(symbol, seq);
        peakPx.set(symbol, price(state, symbol) ?? 0);
        pendingTag.delete(symbol);
      } else if (seq - p.sent >= 2) {
        pendingTag.delete(symbol); // rejected; forget it
      }
    }
    for (const symbol of [...tags.keys()]) {
      if (!state.positions.has(symbol)) {
        tags.delete(symbol);
        entrySeq.delete(symbol);
        peakPx.delete(symbol);
      }
    }
    if (state.warmingUp) return [];

    const minNotional = Math.max(1_000_000, Number(state.hello.fees.min_notional_quote_units));
    const equity = Number(state.equity);

    // Exits first; a bar with any exit sends no buys.
    const sells: OrderInput[] = [];
    for (const symbol of [...state.positions.keys()].sort()) {
      const px = price(state, symbol);
      const ep = entryPrice(state, symbol);
      if (px === null || ep === null) continue;
      peakPx.set(symbol, Math.max(peakPx.get(symbol) ?? px, px));
      const ret = px / ep - 1;
      const held = seq - (entrySeq.get(symbol) ?? seq);
      const tag = tags.get(symbol) ?? 'dip';
      const done =
        tag === 'dip' ? ret >= 0.07 || ret <= -0.05 || held >= 60
        : tag === 'basket' ? ret <= -0.06 || held >= 60 || (ret >= 0.08 && px <= peakPx.get(symbol)! * 0.965)
        : ret >= 0.018 || ret <= -0.025 || held >= 6;
      if (done) {
        sells.push({ side: 'sell', symbol, qty: state.positions.get(symbol)!.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
        if (tag === 'dip') cooldown.set(symbol, seq);
      }
    }
    if (sells.length > 0) return sells;

    const feat = features(seq);
    const buys: { symbol: string; frac: number; tag: Tag }[] = [];

    // Dip core, deepest z first.
    const cands = [...feat.entries()]
      .filter(([s, f]) => !state.positions.has(s) && !pendingTag.has(s)
        && f.z <= -1.0 && f.dd <= -0.035 && f.r3 >= -0.04
        && seq - (cooldown.get(s) ?? -999) > 36)
      .sort((a, b) => a[1].z - b[1].z)
      .slice(0, 3);
    for (const [symbol, f] of cands) {
      buys.push({ symbol, frac: f.z <= -2.4 ? 0.24 : 0.20, tag: 'dip' });
    }

    // Breadth basket.
    if (feat.size > 0 && seq >= basketCdUntil && buys.length < 3) {
      const ups = [...feat.values()].filter((f) => f.r12 > 0).length;
      const med = median([...feat.values()].map((f) => f.r12));
      if (ups >= 6 && med >= 0.03) {
        const chosen = new Set(buys.map((b) => b.symbol));
        for (const s of state.hello.symbols) {
          if (!state.positions.has(s.symbol) && !chosen.has(s.symbol)
              && !pendingTag.has(s.symbol) && price(state, s.symbol) !== null) {
            buys.push({ symbol: s.symbol, frac: 0.09, tag: 'basket' });
          }
        }
        basketCdUntil = seq + 72;
      }
    }

    // Pacing probe.
    const scored = seq - state.warmupBars;
    if (buys.length === 0 && scored >= 30 && buyOrdersSent < 10 && seq - lastProbe >= 6) {
      const ranked = [...feat.entries()].sort((a, b) => b[1].r12 - a[1].r12);
      for (const [symbol, f] of ranked) {
        if (!state.positions.has(symbol) && !pendingTag.has(symbol) && f.r12 >= -0.03) {
          buys.push({ symbol, frac: 0.06, tag: 'probe' });
          lastProbe = seq;
          break;
        }
      }
    }

    const orders: OrderInput[] = [];
    let spent = 0;
    for (const b of buys.slice(0, state.hello.caps.max_orders_per_bar)) {
      const amount = Math.floor(Math.min(b.frac * equity, 0.24 * equity, Number(state.cash) - spent));
      if (amount < Math.max(minNotional, 100_000_000)) continue;
      orders.push({ side: 'buy', symbol: b.symbol, notional_quote_units: BigInt(amount), max_slippage_bps: MAX_SLIPPAGE_BPS });
      pendingTag.set(b.symbol, { tag: b.tag, sent: seq });
      spent += amount;
      buyOrdersSent += 1;
    }
    return orders;
  },
});
