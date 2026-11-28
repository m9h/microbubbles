import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ultratrace_ulm import beamform_core as core


class TxWorkspaceTests(unittest.TestCase):
    def test_budget_tiles_scan_points_and_preserves_every_arrival(self):
        rng = np.random.default_rng(42)
        for elements in (4, 8):
            with self.subTest(elements=elements):
                rx = rng.random((elements, 3), dtype=np.float32)
                scan = rng.random((19, 3), dtype=np.float32)
                delays = rng.random((3, elements), dtype=np.float32)
                norm = Mock(wraps=np.linalg.norm)
                xp = SimpleNamespace(empty=np.empty, float32=np.float32, min=np.min,
                                     newaxis=None, linalg=SimpleNamespace(norm=norm))
                arrivals = core._tx_arrivals(xp, rx, scan, delays, 1/1540, 1024)
                dc = np.linalg.norm(rx[None, :, :] - scan[:, None, :], axis=2) * (1/1540)
                expected = np.stack([(dc + delay).min(axis=1) for delay in delays])
                np.testing.assert_array_equal(arrivals, expected)
                self.assertGreater(norm.call_count, 1)
                for call in norm.call_args_list:
                    self.assertLessEqual(np.prod(call.args[0].shape[:2]) * 32, 1024)
                with self.assertRaises(ValueError):
                    core._tx_arrivals(xp, rx, scan, delays, 1/1540, 1)
