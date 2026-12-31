import unittest
from unittest.mock import Mock, patch

import numpy as np

import lns_isotopy as search


class CampaignLoggingTests(unittest.TestCase):
    def run_campaign(self, isotopy=False):
        events = []
        calls = 0
        rng = Mock()
        rng.random.return_value = 0.0 if isotopy else 1.0

        def residual(*args):
            nonlocal calls
            calls += 1
            value = 4 if calls <= 2 else (2 if calls == 3 and isotopy else 5)
            return value, np.zeros((6, 13), dtype=np.uint8)

        with patch.object(search.itertools, 'combinations', return_value=[(0, 1)]), \
                patch.object(search.random, 'Random', return_value=rng), \
                patch.object(search, 'residual_and_W', side_effect=residual), \
                patch.object(search, 'iso_move', side_effect=lambda U, V, T, accs, rng: (U, V, T, accs)), \
                patch.object(search, 'mutate_coeff', side_effect=lambda U, V, rng: (U, V)), \
                patch.object(search, 'emit', side_effect=lambda event: events.append(event.copy())):
            search.campaign()
        return events

    def test_initial_residual_is_included_in_global_best(self):
        events = self.run_campaign()
        self.assertEqual(events[-1]['global_best'], 4)
        self.assertEqual(events[-2]['final_res'], 4)

    def test_isotopy_residual_is_included_in_global_best(self):
        events = self.run_campaign(isotopy=True)
        self.assertEqual(events[-1]['global_best'], 2)
        self.assertEqual(events[-2]['final_res'], 2)
        self.assertTrue(any(event.get('residual') == 2 for event in events if event['kind'] == 'best'))


if __name__ == '__main__':
    unittest.main()
