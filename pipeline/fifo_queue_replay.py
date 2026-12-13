"""Small-order counterfactual FIFO replay. Executions, never cancellations, cause fills.

Displayed priority is inferred from feed order. Price changes and size increases
lose priority. Historical fills are subtracted once, before subsequent C/M.
No implied queue or endogenous impact is reconstructed: this is a research model.
"""
import numpy as np
from numba import njit

NS = 1_000_000_000
DELAY = 50_000_000
WAIT = 5 * NS
MISSING = -2147483648


@njit(cache=True)
def _capture_book(i, bb, aa, segment, prices, effective, quotes, depth):
    quotes[i, 0], quotes[i, 1], quotes[i, 2] = prices[bb], prices[aa], segment
    for sd in range(2):
        step = -1 if sd == 0 else 1
        rank = bb if sd == 0 else aa
        best = prices[rank]
        while 0 <= rank < len(prices):
            distance = step * (np.int64(prices[rank]) - np.int64(best))
            if distance >= depth.shape[2]:
                break
            depth[i, sd, distance] = effective[sd, rank]
            rank += step


@njit(cache=True)
def replay(ts, action, side, rank, prices, qty, slot, flags, count,
           targets, limits, directions, ttl_ns, snapshots=None):
    """Replay fills. Optional (times, quotes, depth) arrays expose a read-only book prefix."""
    n, z = len(ts), len(targets)
    # Pending -> live -> filled / expired / post-only rejected / unknown.
    status = np.zeros(z, np.int8)
    joined = np.full(z, -1, np.int64)
    filled = np.full(z, -1, np.int64)
    closed = np.full(z, -1, np.int64)
    join_index = np.full(z, -1, np.int64)
    ahead = np.zeros(z, np.int64)
    initial_ahead = np.zeros(z, np.int64)
    entry_price = limits.copy()
    marketable = np.zeros(z, np.bool_)
    bid = np.full(n, MISSING, np.int32)
    ask = np.full(n, MISSING, np.int32)
    complete = np.zeros(n, np.bool_)
    segment = np.zeros(n, np.int32)
    p = np.zeros(count, np.int64)
    s = np.zeros(count, np.int8)
    q = np.zeros(count, np.int64)
    pending = np.zeros(count, np.int64)
    priority = np.zeros(count, np.int64)
    epoch = np.zeros(count, np.int64)
    # Compression changes addresses only; full-day prices supply no future state.
    levels = np.zeros((2, len(prices)), np.int64)
    effective = np.zeros_like(levels)
    generation, seg, bb, aa = 1, 0, -1, len(prices)
    active = np.empty(z, np.int64)
    na, cursor = 0, 0
    last_complete, bad, last_quote_t = False, False, -1
    unmatched_fill = 0
    sampled = 0
    for i in range(n):
        t = ts[i]
        if snapshots is not None:
            times, snap_quotes, snap_depth = snapshots
            # Process all messages at the target timestamp first. The next
            # message only seals the prefix and cannot change the sampled book.
            while sampled < len(times) and times[sampled] < t:
                if last_complete and times[sampled] - last_quote_t <= 60 * NS:
                    _capture_book(sampled, bb, aa, seg, prices, effective, snap_quotes, snap_depth)
                sampled += 1
        gap = i > 0 and t - ts[i - 1] > 300 * NS
        if gap or ((flags[i] & 4) and not bad):
            seg += 1
            last_complete = False
            if flags[i] & 4:
                bad = True
            for k in range(na):
                j = active[k]
                status[j], closed[j] = 5, t
            na = 0
        # Inject between packets, only after all feed messages at equal timestamps.
        while cursor < z and targets[cursor] < t:
            j = cursor
            if t - targets[j] > WAIT and not last_complete:
                status[j], closed[j] = 5, targets[j] + WAIT
                cursor += 1
                continue
            if not last_complete:
                break
            at = max(targets[j], last_quote_t)
            if at - targets[j] > WAIT or at - last_quote_t > 60 * NS:
                status[j], closed[j] = 5, at
            elif (directions[j] == 0 and limits[j] >= prices[aa]) or \
                 (directions[j] == 1 and limits[j] <= prices[bb]):
                # Native limit orders can execute immediately; do not assume
                # an unverified post-only rejection at the exchange.
                status[j], joined[j], filled[j], closed[j] = 2, at, at, at
                entry_price[j] = prices[aa] if directions[j] == 0 else prices[bb]
                marketable[j] = True
            elif np.searchsorted(prices, limits[j]) >= len(prices) or \
                 prices[np.searchsorted(prices, limits[j])] != limits[j]:
                status[j], closed[j] = 5, at
            else:
                status[j], joined[j], join_index[j] = 1, at, i
                ahead[j] = effective[directions[j], np.searchsorted(prices, limits[j])]
                initial_ahead[j] = ahead[j]
                active[na], na = j, na + 1
            cursor += 1
        # Expiry includes cancellation acknowledgement latency.
        k = 0
        while k < na:
            j = active[k]
            expiry = joined[j] + ttl_ns + DELAY
            if t >= expiry:
                status[j], closed[j] = 3, expiry
                na -= 1
                active[k] = active[na]
            else:
                k += 1
        a, sd, px, size, oid = action[i], side[i], rank[i], qty[i], slot[i]
        if a == 4:
            levels[:] = 0
            effective[:] = 0
            generation += 1
            seg += 1
            bb, aa, bad, last_complete = -1, len(prices), False, False
            for k in range(na):
                j = active[k]
                status[j], closed[j] = 5, t
            na = 0
            segment[i] = seg
            continue
        known = epoch[oid] == generation
        # F on an order behind our hypothetical order proves one lot reached us.
        # T strictly through the price is a separate execution witness.
        k = 0
        while k < na:
            j = active[k]
            witness = a == 6 and known and s[oid] == directions[j] and prices[p[oid]] == limits[j] \
                      and priority[oid] >= join_index[j] and size > 0
            through = a == 5 and sd < 2 and sd != directions[j] and size > 0 and px >= 0 \
                      and ((directions[j] == 0 and prices[px] < limits[j]) or
                           (directions[j] == 1 and prices[px] > limits[j]))
            if (witness or through) and ahead[j] == 0:
                status[j], filled[j], closed[j] = 2, t, t
                na -= 1
                active[k] = active[na]
            else:
                k += 1
        if a == 6 and known and size > 0:
            old_eff = max(q[oid] - pending[oid], 0)
            pending[oid] += size
            used = old_eff - max(q[oid] - pending[oid], 0)
            effective[s[oid], p[oid]] -= used
            for k in range(na):
                j = active[k]
                if s[oid] == directions[j] and prices[p[oid]] == limits[j] and priority[oid] < join_index[j]:
                    ahead[j] = max(0, ahead[j] - used)
        elif a == 6 and not known and size > 0:
            unmatched_fill += 1
        elif a in (1, 2, 3):
            if known:
                op, os, oq, old_pending, old_priority = p[oid], s[oid], q[oid], pending[oid], priority[oid]
                old_eff = max(oq - old_pending, 0)
                levels[os, op] -= oq
                effective[os, op] -= old_eff
                for k in range(na):
                    j = active[k]
                    if os == directions[j] and prices[op] == limits[j] and old_priority < join_index[j]:
                        ahead[j] = max(0, ahead[j] - old_eff)
            if a == 3 and known:
                nq = max(0, oq - size)
                new_pending = max(0, old_pending - min(size, oq))
                np_, ns_, pri = op, os, old_priority
            elif a in (1, 2) and sd < 2 and px >= 0:
                nq, np_, ns_ = size, px, sd
                keep = known and a == 2 and px == op and sd == os and size <= oq
                new_pending = max(0, old_pending - max(0, oq - size)) if keep else 0
                pri = old_priority if keep else i
            else:
                nq, np_, ns_, new_pending, pri = 0, 0, 0, 0, i
            q[oid], p[oid], s[oid], pending[oid], priority[oid], epoch[oid] = nq, np_, ns_, new_pending, pri, generation
            if nq > 0:
                levels[ns_, np_] += nq
                new_eff = max(nq - new_pending, 0)
                effective[ns_, np_] += new_eff
                for k in range(na):
                    j = active[k]
                    if ns_ == directions[j] and prices[np_] == limits[j] and pri < join_index[j]:
                        ahead[j] += new_eff
                pp = np_
                if ns_ == 0 and pp > bb:
                    bb = pp
                if ns_ == 1 and pp < aa:
                    aa = pp
            while bb >= 0 and levels[0, bb] == 0:
                bb -= 1
            while aa < len(levels[1]) and levels[1, aa] == 0:
                aa += 1
        last_complete = bool(flags[i] & 128) and not bad and bb >= 0 and aa < len(levels[1]) and bb < aa
        if last_complete:
            bid[i], ask[i], complete[i], last_quote_t = prices[bb], prices[aa], True, t
        segment[i] = seg
    if snapshots is not None:
        times, snap_quotes, snap_depth = snapshots
        while sampled < len(times) and last_complete and times[sampled] - last_quote_t <= 60 * NS:
            _capture_book(sampled, bb, aa, seg, prices, effective, snap_quotes, snap_depth)
            sampled += 1
    for k in range(na):
        j = active[k]
        expiry = joined[j] + ttl_ns + DELAY
        status[j] = 3 if expiry <= ts[-1] else 5
        closed[j] = min(expiry, ts[-1])
    for j in range(cursor, z):
        status[j], closed[j] = 5, ts[-1]
    return status, joined, filled, closed, initial_ahead, bid, ask, complete, segment, unmatched_fill, entry_price, marketable


def quotes(ts, bid, ask, complete, segment, when):
    """Actual time and segment returned: no stale quote masquerades as arrival."""
    rows = np.flatnonzero(complete)
    if not len(rows):
        return np.full(len(when), -1), np.asarray(when)
    raw = np.searchsorted(ts, when, side='right') - 1
    clamp = np.clip(raw, 0, len(ts) - 1)
    now = (raw >= 0) & complete[clamp]
    nxt = np.searchsorted(rows, raw + 1)
    has = nxt < len(rows)
    row = np.where(now, clamp, rows[np.minimum(nxt, len(rows) - 1)])
    at = np.where(now, when, np.maximum(when, ts[row]))
    ok = (now | has) & (at - when <= WAIT) & (at - ts[row] <= 60 * NS) & (segment[row] == segment[clamp])
    return np.where(ok, row, -1), at
