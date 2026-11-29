"""Budget policy tests with a fully fake CUDA object; no GPU initialization."""
import json
from types import SimpleNamespace
import unittest
from unittest import mock


from seethrough.runtime import budget


class MemoryBudgetTests(unittest.TestCase):
    def setUp(self):
        self.cuda = SimpleNamespace(
            is_available=mock.Mock(return_value=True),
            current_device=mock.Mock(return_value=0),
            get_device_properties=mock.Mock(return_value=SimpleNamespace(total_memory=16 * 2**30)),
            set_per_process_memory_fraction=mock.Mock(),
            empty_cache=mock.Mock())
        self.platform = SimpleNamespace(platform='win32')
        for patcher in (mock.patch.object(budget, 'torch', SimpleNamespace(cuda=self.cuda)),
                        mock.patch.object(budget, 'sys', self.platform),
                        mock.patch.object(budget, '_applied_fractions', {})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_windows_automatic_budget_and_reuse(self):
        report = budget.configure_memory_budget()
        self.assertEqual(report['source'], 'windows_default')
        self.assertIsNone(report['requested_gb'])
        self.assertAlmostEqual(report['limit_gb'], 14.4)
        self.assertEqual(report['fraction'], 0.9)
        self.cuda.set_per_process_memory_fraction.assert_called_once_with(0.9, 0)
        self.cuda.empty_cache.assert_called_once()
        self.assertEqual(budget.configure_memory_budget(), report)
        self.cuda.set_per_process_memory_fraction.assert_called_once()
        self.cuda.empty_cache.assert_called_once()
        json.dumps(report, allow_nan=False)

    def test_linux_automatic_preserves_existing_explicit_limit(self):
        self.platform.platform = 'linux'
        report = budget.configure_memory_budget(8)
        self.assertEqual(report['requested_gb'], 8)
        self.assertEqual(report['fraction'], 0.5)
        self.assertIsNone(budget.configure_memory_budget())
        self.cuda.set_per_process_memory_fraction.assert_called_once_with(0.5, 0)
        self.cuda.empty_cache.assert_called_once()

    def test_linux_default_does_not_query_cuda(self):
        self.platform.platform = 'linux'
        self.assertIsNone(budget.configure_memory_budget())
        self.cuda.is_available.assert_not_called()
        self.cuda.set_per_process_memory_fraction.assert_not_called()
        self.cuda.empty_cache.assert_not_called()

    def test_explicit_zero_restores_full_allowance_and_caps_large_requests(self):
        report = budget.configure_memory_budget(10.5)
        self.assertEqual(report['limit_gb'], 10.5)
        self.assertEqual(report['source'], 'explicit')
        report = budget.configure_memory_budget(0)
        self.assertEqual(report['requested_gb'], 0)
        self.assertEqual(report['fraction'], 1.0)
        self.cuda.set_per_process_memory_fraction.assert_called_with(1.0, 0)
        self.assertEqual(self.cuda.empty_cache.call_count, 2)
        report = budget.configure_memory_budget(100)
        self.assertEqual(report['requested_gb'], 100)
        self.assertEqual(report['limit_gb'], 16)
        self.assertEqual(self.cuda.empty_cache.call_count, 2)
        self.assertEqual(self.cuda.set_per_process_memory_fraction.call_count, 2)

    def test_initial_explicit_zero_does_not_flush_unchanged_pool(self):
        report = budget.configure_memory_budget(0)
        self.assertEqual(report['fraction'], 1.0)
        self.cuda.set_per_process_memory_fraction.assert_called_once_with(1.0, 0)
        self.cuda.empty_cache.assert_not_called()

    def test_windows_auto_can_replace_previous_explicit_request(self):
        budget.configure_memory_budget(8)
        report = budget.configure_memory_budget()
        self.assertEqual(report['fraction'], 0.9)
        self.assertIsNone(report['requested_gb'])
        self.assertEqual(self.cuda.empty_cache.call_count, 2)

    def test_no_gpu_returns_none_for_all_valid_inputs(self):
        self.cuda.is_available.return_value = False
        for value in (None, 0, 8):
            self.assertIsNone(budget.configure_memory_budget(value))
        self.cuda.current_device.assert_not_called()
        self.cuda.set_per_process_memory_fraction.assert_not_called()
        self.cuda.empty_cache.assert_not_called()

    def test_invalid_numbers_are_rejected_before_cuda_queries(self):
        for value in (-1, float('nan'), float('inf'), float('-inf'), 'abc', ''):
            with self.subTest(value=value), self.assertRaises(ValueError):
                budget.configure_memory_budget(value)
        self.cuda.is_available.assert_not_called()
        self.cuda.set_per_process_memory_fraction.assert_not_called()

    def test_failed_budget_application_is_not_cached(self):
        self.cuda.set_per_process_memory_fraction.side_effect = RuntimeError('mock CUDA failure')
        with self.assertRaises(RuntimeError):
            budget.configure_memory_budget(8)
        self.assertFalse(budget._applied_fractions)
        self.cuda.set_per_process_memory_fraction.side_effect = None
        budget.configure_memory_budget(8)
        self.assertEqual(self.cuda.set_per_process_memory_fraction.call_count, 2)


class RecommendTiersTests(unittest.TestCase):
    def _recommend(self, vram_gb, available=True):
        import torch
        from seethrough.runtime import hardware
        with mock.patch.object(torch.cuda, 'is_available', return_value=available), \
             mock.patch.object(torch.cuda, 'get_device_properties',
                               return_value=SimpleNamespace(total_memory=vram_gb * 2**30)):
            return hardware.recommend_config()

    def test_depth_resolution_follows_capacity_tiers(self):
        self.assertEqual(self._recommend(6)['resolution_depth'], 512)
        self.assertEqual(self._recommend(8)['resolution_depth'], 768)
        self.assertEqual(self._recommend(12)['resolution_depth'], 768)
        self.assertEqual(self._recommend(16)['resolution_depth'], 768)
        self.assertEqual(self._recommend(24)['resolution_depth'], 768)
        self.assertEqual(self._recommend(0, available=False)['resolution_depth'], 512)

    def test_tiers_keep_existing_resolution_and_nf4_rows(self):
        rec = self._recommend(16)
        self.assertEqual((rec['nf4'], rec['resolution'], rec['export_size']), (True, 1280, 2048))
        rec = self._recommend(24)
        self.assertEqual(rec['nf4'], False)


if __name__ == '__main__':
    unittest.main()
