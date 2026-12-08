"""CPU bonus evidence: python -m unittest submission.stretch.test_bonus -v."""

import unittest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.dr_grpo import aggregate_dr_grpo
from submission.stretch.json_verifier import verify_json


class JSONVerifierTests(unittest.TestCase):
    def test_valid_signed_and_zero_values(self):
        for value in (0, -12, 12, 987654321):
            with self.subTest(value=value):
                self.assertEqual(verify_json('{"net_quantity": %d}' % value, str(value)), 1.0)
        self.assertEqual(verify_json(' \n {"net_quantity":12}\n', '12'), 1.0)

    def test_duplicate_keys_in_both_orders(self):
        for text in ('{"net_quantity":99,"net_quantity":12}',
                     '{"net_quantity":12,"net_quantity":99}',
                     '{"net_quantity":12,"net_quantity":12}',
                     r'{"net_quantity":99,"net_\u0071uantity":12}'):
            with self.subTest(text=text):
                self.assertEqual(verify_json(text, '12'), 0.0)

    def test_bool_is_not_integer(self):
        self.assertEqual(verify_json('{"net_quantity":true}', '1'), 0.0)
        self.assertEqual(verify_json('{"net_quantity":false}', '0'), 0.0)

    def test_wrong_value_and_wrong_types(self):
        for literal in ('13', '12.0', '1.2e1', '"12"', 'null', '[]', '{}', 'NaN', 'Infinity'):
            with self.subTest(literal=literal):
                self.assertEqual(verify_json('{"net_quantity":' + literal + '}', '12'), 0.0)

    def test_schema_and_full_document(self):
        for text in ('{}', '[]', '12', '{"other":12}',
                     '{"net_quantity":12,"note":"ok"}',
                     '{"net_quantity":12} trailing',
                     '```json\n{"net_quantity":12}\n```',
                     '{"net_quantity":012}', '{"net_quantity":12,}'):
            with self.subTest(text=text):
                self.assertEqual(verify_json(text, '12'), 0.0)

    def test_truncation_and_invalid_arguments(self):
        self.assertEqual(verify_json('{"net_quantity":12}', '12', True), 0.0)
        for answer in ('012', '+12', ' 12', '-0', 12, True, None):
            self.assertEqual(verify_json('{"net_quantity":12}', answer), 0.0)
        self.assertEqual(verify_json(None, '12'), 0.0)
        self.assertEqual(verify_json('{"net_quantity":12}', '12', 0), 0.0)


class DrGRPOTests(unittest.TestCase):
    def test_hand_calculated_three_aggregations(self):
        # Kept losses: [-1] and [1,1,1]. Sum=2; B=2; Lmax=4.
        # GRPO=(-1+1)/2=0; DAPO=2/4=0.5; Dr.GRPO=2/(2*4)=0.25.
        losses, mask = [[-1], [1, 1, 1, 99]], [[1], [1, 1, 1, 0]]
        self.assertEqual(aggregate_loss(losses, mask, 'grpo'), 0.0)
        self.assertEqual(aggregate_loss(losses, mask, 'dapo'), 0.5)
        self.assertEqual(aggregate_dr_grpo(losses, mask, 4), 0.25)

    def test_from_advantages_and_clipped_ratios(self):
        # No reward std scaling: [1,0] -> [0.5,-0.5].
        adv, _ = group_advantages([1, 0], 2, scale='none')
        # Positive: -min(1.25*.5,1.2*.5)=-.6.
        # Negative: -min(.75*-.5,.8*-.5)=.4, repeated 3 times.
        losses = [[clipped_token_loss(1.25, adv[0])],
                  [clipped_token_loss(.75, adv[1])] * 3]
        self.assertAlmostEqual(aggregate_dr_grpo(losses, [[1], [1, 1, 1]], 4), .075)

    def test_padding_does_not_change_result(self):
        self.assertEqual(aggregate_dr_grpo([[2]], [[1]], 4), .5)
        self.assertEqual(aggregate_dr_grpo([[2, -999, 999]], [[1, 0, 0]], 4), .5)

    def test_fixed_denominator_and_empty_rows(self):
        self.assertEqual(aggregate_dr_grpo([[2]], [[1]], 8), .25)
        self.assertEqual(aggregate_dr_grpo([[2], []], [[1], []], 4), .25)
        self.assertEqual(aggregate_dr_grpo([[2]], [[0]], 4), 0.0)
        self.assertEqual(aggregate_dr_grpo([], [], 4), 0.0)

    def test_reject_invalid_shapes_masks_and_values(self):
        for losses, mask, length in (([[1]], [], 4), ([[1]], [[]], 4),
                                     ([[1]], [[True]], 4), ([[True]], [[1]], 4),
                                     ([[float('nan')]], [[1]], 4),
                                     ([[1, 2]], [[1, 1]], 1), ([[1]], [[1]], 0),
                                     ([[1]], [[1]], True)):
            with self.subTest(losses=losses, mask=mask, length=length):
                with self.assertRaises(ValueError):
                    aggregate_dr_grpo(losses, mask, length)


if __name__ == '__main__':
    unittest.main()
