"""Deterministic next-item and fixed-prefix evaluation samples."""
from collections import defaultdict
from datetime import date, timedelta
from typing import NamedTuple

DAY = 86400


class Event(NamedTuple):
    user: int
    item: int
    timestamp: int
    line: int


def utc_day(timestamp):
    return (date(1970, 1, 1) + timedelta(days=timestamp // DAY)).isoformat()


def leave_last(events, realtime, minimum=1):
    """One validation event, then R test events. Only the last is scored."""
    if type(realtime) is not int or realtime < 1:
        raise ValueError("realtime_length must be a positive integer")
    users = defaultdict(list)
    for e in events:
        users[e.user].append(e)
    train, validation, test = {}, {}, {}
    for user in sorted(users):
        seq = sorted(users[user], key=lambda e: (e.timestamp, e.line))
        cut = len(seq) - realtime - 1
        if cut < minimum:
            raise ValueError(f"user {user} has fewer than {minimum} training events")
        train[user] = seq[:cut]
        validation[user] = seq[cut:cut + 1]
        test[user] = seq[cut + 1:]
    return train, validation, test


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


def final_target(train, validation, test, width, realtime):
    """Cloud sees train only. Edge also sees validation and all pre-target test events."""
    if not 1 <= realtime <= width:
        raise ValueError("realtime_length must be between 1 and history_length")
    for user, events in test.items():
        if len(validation[user]) != 1 or len(events) != realtime:
            raise ValueError("inconsistent held-out lengths")
        target = events[-1]
        base = [e.item for e in train[user]]
        recent = validation[user] + events[:-1]
        live = [e.item for e in recent]
        yield dict(user_id=user, timestamp=target.timestamp, target_line=target.line,
                   target=target.item, train_count=len(base),
                   cloud_history=padded(base, width), cloud_length=min(len(base), width),
                   realtime_items=live, realtime_length=realtime,
                   edge_history=padded(base + live, width),
                   edge_length=min(len(base) + realtime, width),
                   same_day_as_latest=recent[-1].timestamp // DAY == target.timestamp // DAY)
