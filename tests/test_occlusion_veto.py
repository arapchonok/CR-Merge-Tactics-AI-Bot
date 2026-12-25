"""Units under merge/spawn flashes must stay unread, never become Spear Goblin (recordings)."""
import unittest
from pathlib import Path

import numpy as np

from contracts import HexCoord
from mt_data import TROOPS, is_board_modifier
from mt_vision import DEFAULT_BANK_PATH, PATCH_FEATURE_DIM, _occlusion_veto

FRAMES = Path(__file__).resolve().parents[1] / "runs/flight_recorder/session_rec15/frames"


class OcclusionVetoRuleTests(unittest.TestCase):
    def test_no_occlusion_set_never_vetoes(self):
        self.assertFalse(_occlusion_veto(0.61, np.zeros(0, np.float32)))

    def test_occlusion_at_least_as_close_as_troop_vetoes(self):
        self.assertTrue(_occlusion_veto(0.80, np.array([0.3, 0.81])))
        self.assertTrue(_occlusion_veto(0.90, np.array([0.90])))

    def test_troop_needs_the_usual_margin_below_clear_win(self):
        self.assertTrue(_occlusion_veto(0.70, np.array([0.66])))
        self.assertFalse(_occlusion_veto(0.70, np.array([0.64])))
        # A clear match (>= 0.85) only loses when the occlusion score beats it outright.
        self.assertFalse(_occlusion_veto(0.88, np.array([0.86])))


class OcclusionBankTests(unittest.TestCase):
    def test_bank_has_negative_sets_outside_troop_ids(self):
        with np.load(DEFAULT_BANK_PATH) as bank:
            for kind in ("bench", "board"):
                vecs = bank[f"{kind}_occlusion_vecs"]
                self.assertEqual(vecs.ndim, 2)
                self.assertGreater(vecs.shape[0], 0)
                self.assertEqual(vecs.shape[1], PATCH_FEATURE_DIM)
                ids = {str(x) for x in bank[f"{kind}_troop_ids"].tolist()}
                self.assertTrue(all(t in TROOPS or is_board_modifier(t) for t in ids), ids - set(TROOPS))


@unittest.skipUnless((FRAMES / "f0022_m0_r2_act_move_on_board.jpg").is_file(), "Local replay missing")
class FlashedUnitReadTests(unittest.TestCase):
    def _board(self, reader, name):
        import cv2

        rgb = cv2.cvtColor(cv2.imread(str(FRAMES / name)), cv2.COLOR_BGR2RGB)
        return reader.read(rgb).board_slots

    def test_flashed_stab_goblins_are_not_spear_goblins(self):
        from mt_vision import ScreenReader

        reader = ScreenReader()
        for name, hex_ in (("f0022_m0_r2_act_move_on_board.jpg", HexCoord(0, 0)),
                           ("f0104_m0_r4_act_move_on_board.jpg", HexCoord(0, 3)),
                           ("f0112_m0_r4_unknown_unit.jpg", HexCoord(0, 3))):
            slot = self._board(reader, name)[hex_]
            self.assertTrue(slot.occupied, name)
            self.assertIsNone(slot.troop_id, name)

    def test_clear_units_still_read(self):
        from mt_vision import ScreenReader

        reader = ScreenReader()
        board = self._board(reader, "f0107_m0_r4_deploy.jpg")
        self.assertEqual(board[HexCoord(0, 1)].troop_id, "stab_goblin")
        self.assertEqual(board[HexCoord(0, 2)].troop_id, "knight")
        board = self._board(reader, "f0117_m0_r4_act_move_on_board.jpg")
        self.assertEqual(board[HexCoord(0, 0)].troop_id, "stab_goblin")
        self.assertEqual(board[HexCoord(0, 1)].troop_id, "giant")


if __name__ == "__main__":
    unittest.main()
