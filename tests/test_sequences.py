import unittest

from ecc_sid.sequences import DAY, Event, final_target, leave_last, next_items


def seq(user, items, day):
    return [Event(user, item, day * DAY, n) for n, item in enumerate(items, 1)]


class SequenceTests(unittest.TestCase):
    def test_independent_users_and_ties(self):
        events = seq(1, [10, 9, 8, 7, 6], 2) + seq(2, range(1, 7), 1)
        train, val, test = leave_last(events[::-1], 2)
        self.assertEqual([e.item for e in train[1]], [10, 9])
        self.assertEqual([e.item for e in val[1]], [8])
        self.assertEqual([e.item for e in test[1]], [7, 6])
        self.assertEqual([len(p[2]) for p in (train, val, test)], [3, 1, 2])
        self.assertEqual({e for p in (train, val, test) for s in p.values() for e in s},
                         set(events))

    def test_training(self):
        rows = list(next_items({1: seq(1, [1, 2, 3, 4], 1)}, 2, skip=1))
        self.assertEqual([(r["history"], r["target"]) for r in rows],
                         [([0, 1], 2), ([1, 2], 3), ([2, 3], 4)])

    def test_validation_and_test(self):
        train, val, test = leave_last(seq(1, range(1, 6), 2), 2)
        v, = next_items(val, 5, skip=0, prior=train)
        self.assertEqual((v["history"], v["target"]), ([0, 0, 0, 1, 2], 3))
        t, = final_target(train, val, test, 5, 2)
        self.assertEqual(t["cloud_history"], v["history"])
        self.assertEqual(t["realtime_items"], [3, 4])
        self.assertEqual(t["edge_history"], [0, 1, 2, 3, 4])
        self.assertEqual(t["target"], 5)
        self.assertTrue(t["same_day_as_latest"])

    def test_truncation_and_realtime_length(self):
        events = seq(1, range(1, 31), 1) + [Event(1, 31, 2 * DAY, 31)]
        parts = leave_last(events[::-1])
        for r in [1, 2]:
            t, = final_target(*parts, 20, r)
            self.assertEqual(t["target"], 31)
            self.assertEqual(t["cloud_history"], list(range(9, 29)))
            self.assertEqual(t["edge_history"], list(range(9+r, 29+r)))
            self.assertEqual(t["realtime_items"], [29, 30][:r])
            self.assertFalse(t["same_day_as_latest"])
        short = leave_last(seq(1, range(1, 6), 1))
        t, = final_target(*short, 20, 1)
        self.assertEqual(t["edge_history"], [0]*17 + [1, 2, 3])
        self.assertEqual(t["target"], 5)

    def test_invalid_length_does_not_drop_users(self):
        for r in [-1, 0, 1, 3, 4]:
            with self.assertRaises(ValueError):
                leave_last(seq(1, range(5), 1), r)


class BeautyViewTests(unittest.TestCase):
    def test_visibility_and_target(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")
        from ecc_sid.beauty_views import verify_views
        v = dict(h=np.array([[0, 1, 2]]), u=np.array([1]), y=np.array([3]))
        a = dict(v, y=np.array([5]), rt=np.array([[1, 2, 3]]))
        b = dict(a, rt=np.array([[2, 3, 4]]))
        np.testing.assert_array_equal(verify_views(a, v, b), b["rt"])
        with self.assertRaises(AssertionError):
            verify_views(dict(a, rt=np.array([[1, 2, 4]])), v, b)
        with self.assertRaises(AssertionError):
            verify_views(a, v, dict(b, y=np.array([6])))
