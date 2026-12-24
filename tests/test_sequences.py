import unittest

from ecc_sid.sequences import DAY, Event, day_cuts, fixed_prefix, next_items, partition


def seq(user, items, day):
    return [Event(user, item, day * DAY, n) for n, item in enumerate(items, 1)]


class SequenceTests(unittest.TestCase):
    def test_whole_days_and_ties(self):
        events = seq(1, range(1, 9), 1) + seq(1, [10, 9], 2) + seq(1, [11], 3)
        cuts = day_cuts(events, [80, 10, 10])
        self.assertEqual(cuts, (2 * DAY, 3 * DAY))
        train, val, test = partition(events[::-1], cuts)
        self.assertEqual([e.item for e in val[1]], [10, 9])
        self.assertEqual([len(p[1]) for p in (train, val, test)], [8, 2, 1])

    def test_training(self):
        rows = list(next_items({1: seq(1, [1, 2, 3, 4], 1)}, 2, skip=1))
        self.assertEqual([(r["history"], r["target"]) for r in rows],
                         [([0, 1], 2), ([1, 2], 3), ([2, 3], 4)])

    def test_validation_and_test(self):
        events = seq(1, [1, 2, 3], 1) + seq(1, [4, 5, 6, 7], 2) + seq(1, [8, 9, 10], 3)
        train, val, test = partition(events, (2 * DAY, 3 * DAY))
        rows = list(next_items(val, 4, skip=0, prior=train))
        self.assertEqual([r["target"] for r in rows], [4, 5, 6, 7])
        self.assertEqual([r["history"] for r in rows],
                         [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]])
        row, = fixed_prefix(train, test, 4, 2)
        self.assertEqual(row["target"], 10)
        self.assertEqual(row["cloud_history"], [0, 1, 2, 3])
        self.assertEqual(row["realtime_items"], [8, 9])
        self.assertEqual(row["edge_history"], [2, 3, 8, 9])
        self.assertTrue(row["same_day_as_latest"])

    def test_validation_includes_first_and_short_sequences(self):
        rows = list(next_items({1: seq(1, [11], 2), 2: seq(2, [9, 8], 2)},
                               2, skip=0, prior={}))
        self.assertEqual([(r["history"], r["target"]) for r in rows],
                         [([0, 0], 11), ([0, 0], 9), ([0, 9], 8)])

    def test_vary_prefix_and_cold_user(self):
        for rt in (0, 2, 3, 21):
            heldout = {u: seq(u, range(1, rt + u + 1), 3) for u in (0, 1, 2)}
            rows = list(fixed_prefix({}, heldout, 20, rt))
            self.assertEqual([r["user_id"] for r in rows], [1, 2])
            for r in rows:
                self.assertFalse(r["is_main"])
                self.assertEqual(r["target"], rt + 1)
                self.assertEqual(r["cloud_history"], [0] * 20)
                self.assertEqual(r["edge_history"], ([0] * 20 + list(range(1, rt + 1)))[-20:])
        with self.assertRaises(ValueError):
            list(fixed_prefix({}, {}, 20, -1))
