"""Deterministic next-item and fixed-prefix evaluation samples."""
from collections import Counter
from datetime import date, timedelta
from itertools import accumulate
from typing import NamedTuple

DAY = 86400


class Event(NamedTuple):
    user: int
    item: int
    timestamp: int
    line: int


def utc_day(timestamp):
    return (date(1970, 1, 1) + timedelta(days=timestamp // DAY)).isoformat()


def day_cuts(events, percentages):
    """Find nearest cumulative global counts at UTC midnights. Prefer earlier ties."""
    if (len(percentages) != 3 or sum(percentages) != 100
            or any(type(p) is not int or p <= 0 for p in percentages)):
        raise ValueError("expected three positive integer percentages summing to 100")
    daily = Counter(e.timestamp // DAY for e in events)
    days = sorted(daily)
    if len(days) < 3:
        raise ValueError("not enough distinct dates")
    ends = list(accumulate(daily[d] for d in days))
    cuts = []
    for pct in accumulate(percentages[:2]):
        i = min(range(len(days) - 1), key=lambda j: abs(100 * ends[j] - pct * len(events)))
        cuts.append(days[i + 1] * DAY)
    if cuts[0] >= cuts[1]:
        raise ValueError("nearest boundaries leave no validation days")
    return tuple(cuts)


def partition(events, cuts):
    groups = [{}, {}, {}]
    for e in sorted(events, key=lambda x: (x.user, x.timestamp, x.line)):
        split = int(e.timestamp >= cuts[0]) + int(e.timestamp >= cuts[1])
        groups[split].setdefault(e.user, []).append(e)
    return tuple(groups)


def padded(items, width):
    recent = items[-width:]
    return [0] * (width - len(recent)) + recent


def next_items(groups, width, *, skip, prior=None):
    """Skip the train prefix, or use skip=0 and prior=train for full validation."""
    prior = {} if prior is None else prior
    for user, events in groups.items():
        items = [e.item for e in prior.get(user, ())[-width:]]
        for i, e in enumerate(events):
            if i < skip:
                items.append(e.item)
                continue
            yield dict(user_id=user, timestamp=e.timestamp, target_line=e.line,
                       history=padded(items, width),
                       history_length=min(len(items), width), target=e.item)
            items.append(e.item)


def fixed_prefix(train, heldout, width, realtime, minimum=1):
    if type(realtime) is not int or realtime < 0:
        raise ValueError("realtime_length must be a nonnegative integer")
    for user, events in heldout.items():
        if len(events) < realtime + 1:
            continue
        target = events[realtime]
        base = [e.item for e in train.get(user, ())]
        live = [e.item for e in events[:realtime]]
        yield dict(user_id=user, timestamp=target.timestamp, target_line=target.line,
                   target=target.item, train_count=len(base),
                   cloud_history=padded(base, width), cloud_length=min(len(base), width),
                   realtime_items=live, realtime_length=realtime,
                   edge_history=padded(base + live, width),
                   edge_length=min(len(base) + realtime, width),
                   same_day_as_latest=bool(live and events[realtime - 1].timestamp // DAY
                                           == target.timestamp // DAY),
                   is_main=len(base) >= minimum)
