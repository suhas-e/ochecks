#!/usr/bin/env python3
"""RSI(14) touch alerts: closed-bar RSI >= 70 or <= 30 (first bar to get there) -> Discord webhook.

Also: 200 EMA side-change alert (AL = above, AS = below): first bar whose open AND close are both on the new side.
      1h runs the EMA alert only (no RSI).
Usage: python scan.py 5m 1h 4h daily weekly   (any subset)
Env:   DISCORD_WEBHOOK_URL                    (if missing, alerts are only printed)
Data:  Yahoo Finance via yfinance (unofficial, may lag). 4h bars are built from 1h bars.
"""
import os, sys, json
from datetime import timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf
import requests

SYMBOLS = ['SPY', 'QQQ', 'IWM', '^GSPC', '^NDX', '^RUT', 'ES=F', 'ZB=F', 'NQ=F', 'RTY=F',
           'GOOGL', 'AMZN', 'MSFT', 'ABT', 'USO', 'NFLX', 'CRM']
NAMES = {'^GSPC': 'SPX', '^NDX': 'NDX', '^RUT': 'RUT', 'ES=F': 'ES', 'ZB=F': 'ZB', 'NQ=F': 'NQ', 'RTY=F': 'RTY'}
# Extra symbols (from rsi_regime_cycle_scanner.py) scanned on daily + weekly charts only.
EXTRA_SLOW = ['AAPL', 'ABBV', 'ACN', 'ADBE', 'ADI', 'ADP', 'AMD', 'AMGN', 'AON', 'APD', 'AVGO', 'AXP', 'BA', 'BAC', 'BDX', 'BKNG', 'BLK', 'BMY', 'BRK-B', 'BSX', 'C', 'CAT', 'CB', 'CDNS', 'CME', 'COST', 'CSCO', 'CSX', 'CVX', 'DE', 'DHR', 'DUK', 'ELV', 'EOG', 'EQIX', 'ETN', 'FI', 'GE', 'GILD', 'GOOG', 'GS', 'HD', 'HON', 'HUM', 'IBM', 'INTU', 'ISRG', 'ITW', 'JNJ', 'JPM', 'KLAC', 'KO', 'LIN', 'LLY', 'LMT', 'LOW', 'MA', 'MCD', 'MDLZ', 'MDT', 'META', 'MMC', 'MRK', 'MS', 'MU', 'NEE', 'NOC', 'NOW', 'NVDA', 'ORCL', 'PANW', 'PEP', 'PG', 'PGR', 'PLD', 'PM', 'QCOM', 'REGN', 'RTX', 'SBUX', 'SCHW', 'SLB', 'SNPS', 'SO', 'SPGI', 'SYK', 'T', 'TJX', 'TMO', 'TSLA', 'TXN', 'UNH', 'UNP', 'V', 'VRTX', 'WFC', 'WM', 'WMT', 'XOM', 'ZTS']
SYMBOLS = SYMBOLS + [x for x in EXTRA_SLOW if x not in SYMBOLS]
RSI_LEN, OB, OS = 14, 70.0, 30.0
# Group 2: scanned on daily and weekly charts ONLY (no 5m / 4h). Everything else in SYMBOLS runs on all timeframes.
SLOW_ONLY = {'GOOGL', 'AMZN', 'MSFT', 'ABT', 'NFLX', 'CRM', 'USO'} | set(EXTRA_SLOW)
INTRADAY = ('5m', '1h', '4h')
EMA_ONLY = ('1h',)        # timeframes that run the 200 EMA alert only (no RSI touch alert)
LOOKBACK = {'5m': 6, '1h': 4, '4h': 3, 'daily': 3, 'weekly': 3}   # closed bars checked per run (catches late runs)
EMA_LEN = 200
# Periods are long enough to warm up a 200 EMA on every timeframe (yfinance caps: 5m = 60d, 60m = 730d).
CFG = {  # yfinance period / interval
    '5m':     dict(period='60d', interval='5m', prepost=True),   # include pre/after-hours, matches IB chart
    '1h':     dict(period='1y',  interval='60m'),          # EMA alert only
    '4h':     dict(period='1y',  interval='60m'),          # resampled to 4h below
    'daily':  dict(period='2y',  interval='1d'),
    'weekly': dict(period='10y', interval='1wk'),
}
ET = ZoneInfo('America/New_York')
HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, 'state.json')

def key_time(k):
    """Bar timestamp at the end of a state key ('SYM|tf|...|<timestamp>'), used to prune oldest first."""
    try:
        return pd.Timestamp(k.rsplit('|', 1)[1]).tz_convert('UTC')
    except Exception:
        return pd.Timestamp.min.tz_localize('UTC')   # unparseable keys count as oldest

def display(s):
    return NAMES.get(s, s)

def is_closed(bar_start, tf, symbol, now):
    """True if the bar that starts at bar_start has finished (5m / daily / weekly)."""
    if tf == '5m':
        return bar_start + timedelta(minutes=5) <= now
    if tf == '1h':
        end = bar_start + timedelta(hours=1)
        if not symbol.endswith('=F'):                          # stocks/ETFs/indices: last 1h bar (15:30) ends at the 16:00 ET close
            s = bar_start.tz_convert(ET)
            end = min(end, s.replace(hour=16, minute=0, second=0, microsecond=0).tz_convert('UTC'))
        return end <= now
    close_t = (17, 5) if symbol.endswith('=F') else (16, 5)   # ET close + 5 min grace
    d = bar_start.tz_convert(ET).normalize() if bar_start.tzinfo else bar_start.tz_localize(ET).normalize()
    if tf == 'weekly':
        d = d + timedelta(days=4)                              # Friday
    return now >= (d + timedelta(hours=close_t[0], minutes=close_t[1]))

def make_4h(df, sym, now):
    """Build CLOSED 4h bars from 1h bars. Index = bar start (UTC)."""
    d = df[df.index + timedelta(hours=1) <= now]               # drop the forming 1h bar
    if d.empty:
        return d
    n = d.index.tz_convert(ET).tz_localize(None)               # naive Eastern wall-clock time
    if sym.endswith('=F'):                                     # futures: 18:00, 22:00, 02:00 ... 14:00 ET
        start = (n - pd.Timedelta(hours=18)).floor('4h') + pd.Timedelta(hours=18)
        end = start + pd.Timedelta(hours=4)
        end = end.where(~(pd.Series(start.hour, index=n) == 14).values, start + pd.Timedelta(hours=3))  # 14:00-17:00
    else:                                                      # stocks/ETFs/indices: 09:30-13:30, 13:30-16:00 ET
        day = n.normalize()
        first = (n.hour * 60 + n.minute) < (13 * 60 + 30)
        start = day + pd.to_timedelta(np.where(first, 9.5, 13.5), unit='h')
        end = day + pd.to_timedelta(np.where(first, 13.5, 16.0), unit='h')
    g = d.assign(_s=start, _e=end).groupby('_s')
    out = g.agg(Open=('Open', 'first'), High=('High', 'max'), Low=('Low', 'min'), Close=('Close', 'last'), _e=('_e', 'max'))
    idx = out.index.tz_localize(ET, ambiguous='NaT', nonexistent='shift_forward')
    ends = pd.DatetimeIndex(out['_e']).tz_localize(ET, ambiguous='NaT', nonexistent='shift_forward')
    out = out.drop(columns='_e')
    out.index = idx.tz_convert('UTC')
    keep = (~pd.isna(idx)) & (~pd.isna(ends)) & (ends.tz_convert('UTC') <= now)
    return out[keep]

def rsi(close):
    d = close.diff()
    gain = d.clip(lower=0).ewm(com=RSI_LEN - 1, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(com=RSI_LEN - 1, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))

def send(text):
    url = os.environ.get('DISCORD_WEBHOOK_URL')
    print('[ALERT]', text.replace('\n', ' | '))
    if not url:
        return
    try:
        requests.post(url, json={'content': text}, timeout=15).raise_for_status()
    except Exception as e:
        print('[WARN] discord failed:', type(e).__name__)      # never print the URL: it is a secret

def main():
    tfs = [a for a in sys.argv[1:] if a in CFG] or ['5m']
    try:
        seen = set(json.load(open(STATE)))
    except Exception:
        seen = set()
    now = pd.Timestamp.now(tz='UTC')
    new = 0
    for tf in tfs:
        syms = [x for x in SYMBOLS if not (tf in INTRADAY and x in SLOW_ONLY)]
        data = yf.download(syms, group_by='ticker', auto_adjust=False, progress=False, threads=True, **CFG[tf])
        for sym in syms:
            try:
                df = data[sym].dropna(subset=['Close'])
            except Exception:
                print('[WARN] no data', sym, tf); continue
            if df.empty:
                print('[WARN] no data', sym, tf); continue
            if df.index.tz is None:   # daily/weekly dates are exchange-local midnights; intraday naive stamps are UTC
                df.index = df.index.tz_localize(ET if tf in ('daily', 'weekly') else 'UTC')
            if tf == '4h':
                df = make_4h(df, sym, now)
            else:
                while len(df) and not is_closed(df.index[-1], tf, sym, now):   # drop still-forming bar
                    df = df.iloc[:-1]
            if len(df) < RSI_LEN + 5:
                print('[WARN] too few bars', sym, tf, len(df)); continue
            r = rsi(df['Close'])
            for i in (range(max(1, len(df) - LOOKBACK[tf]), len(df)) if tf not in EMA_ONLY else ()):
                pr, cr = r.iloc[i - 1], r.iloc[i]
                if pd.isna(pr) or pd.isna(cr):
                    continue
                for kind, hit in (('OB', cr >= OB and pr < OB), ('OS', cr <= OS and pr > OS)):
                    if not hit:
                        continue
                    key = '%s|%s|%s|%s' % (sym, tf, kind, df.index[i])
                    if key in seen:
                        continue
                    seen.add(key); new += 1
                    t = df.index[i].tz_convert(ET).strftime('%a %b %d %H:%M ET')
                    label = 'RSI >= 70 (overbought)' if kind == 'OB' else 'RSI <= 30 (oversold)'
                    send('%s %s %s\n%s @ %.2f, RSI %.1f\nbar start %s' % (display(sym), tf, kind, label, df['Close'].iloc[i], cr, t))
            # 200 EMA side-change alert: first bar whose open AND close are both on the new side.
            # AL = both above the EMA, AS = both below. Straddling bars (the cross itself) are ignored.
            if len(df) > EMA_LEN + 1:
                ema = df['Close'].ewm(span=EMA_LEN, adjust=False).mean()
                side = np.where((df['Open'] > ema) & (df['Close'] > ema), 1,
                                np.where((df['Open'] < ema) & (df['Close'] < ema), -1, 0))
                side[:EMA_LEN] = 0                                   # EMA warm-up: don't trust early bars
                last_side = 0                                        # most recent full-bar side before bar i
                for i in range(len(df)):
                    s = side[i]
                    if s == 0:
                        continue
                    if last_side != 0 and s != last_side and i >= len(df) - LOOKBACK[tf]:
                        word = 'AL' if s == 1 else 'AS'
                        key = '%s|%s|EMA|%s|%s' % (sym, tf, word, df.index[i])
                        if key not in seen:
                            seen.add(key); new += 1
                            t = df.index[i].tz_convert(ET).strftime('%a %b %d %H:%M ET')
                            send('%s %s %s @ %.2f\n%s' % (word, display(sym), tf, df['Close'].iloc[i], t))
                    last_side = s
    json.dump(sorted(seen, key=key_time)[-3000:], open(STATE, 'w'))   # keep the 3000 NEWEST keys, not the last alphabetically
    print('done, %d new alert(s)' % new)

if __name__ == '__main__':
    main()


