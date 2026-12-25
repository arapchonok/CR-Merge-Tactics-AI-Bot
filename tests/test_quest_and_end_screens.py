"""Dec 16 fixes: single-OK results page, home screen, renamed emblems, Allied Advance priority."""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S16 = ROOT / "runs" / "flight_recorder" / "session_rec37" / "frames"
S13 = ROOT / "runs" / "flight_recorder" / "session_rec22" / "frames"

try:
    import cv2
except ImportError:  # pragma: no cover - system python without OpenCV
    cv2 = None


def _rgb(path: Path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


@unittest.skipIf(cv2 is None or not S16.exists() or not S13.exists(), "recorded frames or OpenCV missing")
class Dec16ScreenTests(unittest.TestCase):
    def test_single_ok_results_page(self):
        from mt_bot import detect_post_match_action
        from mt_results import read_post_match_place

        second = _rgb(S16 / "f4948_m15_r5_act_return_from_scout.jpg")
        kind, pt = detect_post_match_action(second)
        self.assertEqual(kind, "ok")
        self.assertAlmostEqual(pt[0], 0.5, delta=0.05)
        self.assertEqual(read_post_match_place(second), 2)
        third = _rgb(S13 / "f5401_m17_r1_act_return_from_scout.jpg")
        self.assertEqual(detect_post_match_action(third)[0], "ok")
        self.assertEqual(read_post_match_place(third), 3)
        self.assertEqual(detect_post_match_action(_rgb(S16 / "f0373_m0_r6_post_match.jpg"))[0], "play_again")
        # League screen and scouting view keep their own handling.
        self.assertIsNone(detect_post_match_action(_rgb(S16 / "f4950_m15_r5_act_return_from_scout.jpg")))
        self.assertIsNone(detect_post_match_action(_rgb(S16 / "f0025_m0_r2_act_scout_opponent.jpg")))

    def test_home_screen_is_not_a_quest(self):
        from mt_vision import ScreenReader, is_main_menu_frame

        menu = _rgb(S16 / "f4949_m15_r5_act_choose_quest.jpg")
        self.assertTrue(is_main_menu_frame(menu))
        self.assertIsNone(ScreenReader().read(menu).quest_options)
        for name in ("f4948_m15_r5_act_return_from_scout.jpg", "f2051_m6_r4_act_choose_quest.jpg",
                     "f0001_m0_r1_deploy.jpg"):
            self.assertFalse(is_main_menu_frame(_rgb(S16 / name)), name)

    def test_renamed_emblems_are_read(self):
        from mt_vision import ScreenReader

        reader = ScreenReader()
        cases = {
            "f2051_m6_r4_act_choose_quest.jpg": ("bomber_2star", "tank_emblem"),
            "f3787_m11_r3_act_choose_quest.jpg": ("random_recruit", "undead_emblem"),
            "f0424_m1_r2_act_choose_quest.jpg": ("undead_emblem", "random_recruit"),
            "f0052_m0_r2_act_choose_quest.jpg": (None, "goblin_emblem"),
        }
        for name, expected in cases.items():
            got = [q.reward_id for q in reader.read(_rgb(S16 / name)).quest_options]
            for want, have in zip(expected, got):
                if want is not None:
                    self.assertEqual(have, want, name)


class AlliedAdvanceTests(unittest.TestCase):
    def test_team_size_beats_three_star_recruit(self):
        from contracts import HexCoord, MatchShadowState, OwnedUnit, QuestOption, ScreenMode, ScreenObservation
        from mt_brain import RoyaleKingBrain

        obs = ScreenObservation(mode=ScreenMode.QUEST_CHOICE, round_number=4, quest_options=(
            QuestOption(0, "team_size", confidence=0.9), QuestOption(1, "spear_goblin_3star", confidence=0.9)))
        st = MatchShadowState(ruler="dagger_duchess", player_hp=10, round_number=4, team_cap=5,
                              board={HexCoord(0, 1): OwnedUnit("spear_goblin", 2),
                                     HexCoord(3, 1): OwnedUnit("archer", 1, "dagger")})
        self.assertEqual(RoyaleKingBrain(duchess_logic=True).choose_action(obs, st).quest_index, 0)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(cv2 is None or not S16.exists(), "recorded frames or OpenCV missing")
class OpponentRulerTests(unittest.TestCase):
    def test_rulers_read_from_dark_slots_and_voted_by_nameplate(self):
        from mt_vision import ScreenReader

        reader = ScreenReader()
        # Red_D (slot 0, Elixir Loong) and Saulyteeee (slot 3, Spirit Empress, dead) sit on dark slots;
        # caomengde glows red as the next opponent and is not read until a dark frame.
        first = {o.slot: o.ruler for o in reader.read(_rgb(S16 / "f0917_m2_r4_deploy.jpg")).opponents}
        self.assertEqual(first[0], "elixir_loong")
        self.assertEqual(first[3], "spirit_empress")
        self.assertIsNone(first[2])
        self.assertIsNone(first[1])  # self
        reader.read(_rgb(S16 / "f0814_m2_r2_deploy.jpg"))  # caomengde on a dark slot (slot 0)
        later = {o.slot: o.ruler for o in reader.read(_rgb(S16 / "f0954_m2_r5_deploy.jpg")).opponents}
        self.assertEqual(later[2], "spirit_empress")  # Ivy Empress skin, red glow, from the vote
        self.assertEqual(later[0], "elixir_loong")


class EnemyItemProxyTests(unittest.TestCase):
    def test_enemy_items(self):
        from mt_search import enemy_items

        self.assertEqual(enemy_items("pekkas_sword", True), ("pekkas_sword",))
        self.assertEqual(enemy_items(None, True), ("unknown_item",))
        self.assertEqual(enemy_items("unknown", False), ("unknown_item",))
        self.assertEqual(enemy_items(None, False), ())

    def test_unknown_item_becomes_role_item_and_strengthens(self):
        import random

        from mt_combat import _proxy_item, fight
        from mt_data import ITEMS, TROOPS
        from mt_search import SimUnit

        rng = random.Random(3)
        for tid in ("valkyrie", "musketeer", "giant"):
            role = TROOPS[tid].position_role
            for _ in range(20):
                self.assertIn(role, ITEMS[_proxy_item(tid, rng)].preferred_roles)
        ours = (SimUnit("valkyrie", 2, (0, 2)), SimUnit("musketeer", 2, (3, 2)))

        def wins(items):
            theirs = (SimUnit("valkyrie", 2, (0, 2), items), SimUnit("musketeer", 2, (3, 2)))
            return sum(fight(ours, theirs, seed=s).win for s in range(40))

        self.assertLess(wins(("unknown_item",)), wins(()))


@unittest.skipIf(cv2 is None or not S16.exists(), "recorded frames or OpenCV missing")
class EnemyItemBadgeTests(unittest.TestCase):
    def test_scouted_item_ids(self):
        from mt_vision import ScreenReader

        reader = ScreenReader()

        def items(name):
            obs = reader.read(_rgb(S16 / name))
            return {(h.row, h.col): s.item_id for h, s in obs.scouted_board_slots.items() if s.has_item}

        self.assertEqual(items("f0128_m0_r4_scout_enemy_item.jpg")[(2, 4)], "archer_queens_cape")
        self.assertEqual(items("f0663_m1_r6_scout_enemy_item.jpg")[(1, 2)], "superstar_emblem")
        self.assertEqual(items("f1731_m5_r3_scout_enemy_item.jpg")[(0, 3)], "princes_lance")
        self.assertEqual(items("f2520_m7_r4_scout_enemy_item.jpg")[(0, 1)], "fishermans_hook")


class ProjectileFlightTests(unittest.TestCase):
    def test_shot_at_dead_target_is_wasted(self):
        from mt_combat import Combat, CombatParams
        from mt_search import SimUnit

        prm = CombatParams(projectile_base=0.1, projectile_per_hex=0.1)
        c = Combat(((SimUnit("musketeer", 1, (3, 2)),), (SimUnit("knight", 1, (0, 2)),)), None, 1, None,
                   (None, None), (None, None), None, params=prm)
        shooter, target = c.sides[0][0], c.sides[1][0]
        hp = target.hp
        c.kill(shooter, target)
        c.event("shot", shooter, target)
        self.assertEqual(target.hp, hp)  # no damage landed on the removed unit
        self.assertEqual(shooter.attacks, 0)

    def test_calibrated_params_fly(self):
        from mt_combat import default_combat_params

        p = default_combat_params()
        self.assertGreater(p.projectile_base + p.projectile_per_hex, 0)
