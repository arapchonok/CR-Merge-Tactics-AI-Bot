"""Dec 14 orb tracking, full-bench handling, settle check, Pending.outcome, and battle->deploy carry tests."""

from __future__ import annotations

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from contracts import (
    ActionKind as K,
    ArenaOrb,
    BotAction,
    HexCoord,
    MatchShadowState,
    OwnedUnit,
    ScreenMode as Mode,
    ScreenObservation as Obs,
    ShopOffer,
    SlotReading,
)
from mt_actions import Pending
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_layout import DEFAULT_LAYOUT
from mt_state import ShadowStateTracker

ROOT = Path(__file__).resolve().parents[1]
FR_DIR = ROOT / "runs" / "flight_recorder"


def _dist_px(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot((a[0] - b[0]) * 608.0, (a[1] - b[1]) * 1094.0)


def _collect_only_brain(obs: Obs, _state: MatchShadowState) -> BotAction:
    if obs.arena_orbs:
        return BotAction(K.COLLECT_ORB, target_point=obs.arena_orbs[0].center)
    return BotAction(K.WAIT)


def _load_session_keyframes(
    session_name: str, lo: int, hi: int, *, skip_act: bool = False
) -> list[tuple[int, float, str, object]]:
    sess = FR_DIR / session_name
    telem = sess / "telemetry.jsonl"
    if not telem.is_file():
        return []
    import cv2

    out: list[tuple[int, float, str, object]] = []
    for line in telem.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("event") != "keyframe":
            continue
        fn = Path(row["file"]).name
        n = int(fn[1:5])
        if not lo <= n <= hi:
            continue
        if skip_act and "act_" in fn:
            continue
        img_path = sess / row["file"]
        if not img_path.is_file():
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        out.append((n, float(row["mono_ts"]), str(row["category"]), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return out


class TestOrbsDec14Recorded(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from mt_vision import ScreenReader

        cls.reader = ScreenReader()

    def _make_bot(
        self,
        *,
        brain: object,
        now_box: list[float],
        bench: list[OwnedUnit | None] | None = None,
        disable_reconcile: bool = False,
    ) -> tuple[MergeTacticsBot, Mock, Mock, ShadowStateTracker]:
        win, rd = Mock(), Mock()
        win.capture.return_value = (None, (0, 0, 608, 1094))
        win.key_down.return_value = False
        win.manual_input.return_value = False
        tr = ShadowStateTracker(ruler="dagger_duchess")
        if bench is not None:
            tr.state.bench[:] = bench
        bot = MergeTacticsBot(
            window=win,
            reader=rd,
            brain=brain,
            tracker=tr,
            layout=DEFAULT_LAYOUT,
            auto_play_again=False,
            time_fn=lambda: now_box[0],
            sleep_fn=lambda _: None,
        )
        if disable_reconcile:
            bot.tracker.reconcile = lambda *a, **k: None
        return bot, win, rd, tr

    def test_t1_full_bench_at_most_one_tap_per_orb(self) -> None:
        frames = _load_session_keyframes("session_rec26", 650, 692)
        if not frames:
            self.skipTest("local replay session_rec26 unavailable")
        now_box = [0.0]
        brain = Mock()
        brain.choose_action.side_effect = _collect_only_brain
        bench = [
            OwnedUnit(t, 1)
            for t in ("stab_goblin", "bandit", "mega_knight", "firecracker", "archer")
        ]
        bot, win, rd, _ = self._make_bot(
            brain=brain, now_box=now_box, bench=bench, disable_reconcile=True
        )
        taps: list[tuple[float, float]] = []
        for _n, ts, _cat, rgb in frames:
            obs = self.reader.read(rgb)
            now_box[0] = max(now_box[0], ts) if now_box[0] else ts
            win.capture.return_value = (rgb, (0, 0, 608, 1094))
            rd.read.return_value = obs
            before = win.tap.call_count
            _, act, _ = bot.step()
            if win.tap.call_count > before and act.target_point is not None:
                taps.append(act.target_point)

        # Group taps into distinct orb clusters (<= 30 px): each orb must be tapped <= 1 time!
        clusters: list[list[tuple[float, float]]] = []
        for pt in taps:
            placed = False
            for cl in clusters:
                if _dist_px(cl[0], pt) <= 30.0:
                    cl.append(pt)
                    placed = True
                    break
            if not placed:
                clusters.append([pt])

        self.assertGreaterEqual(len(taps), 1, "Expected at least 1 probe tap on T1 orbs")
        self.assertLessEqual(len(taps), 2, f"Expected <= 2 total taps across 2 orbs, got {taps}")
        for cl in clusters:
            self.assertLessEqual(len(cl), 1, f"Orb cluster tapped > 1 time: {cl}")

    def test_t3_falling_orb_waits_to_settle_before_tapping(self) -> None:
        frames = _load_session_keyframes("session_rec22", 21, 32)
        if not frames:
            self.skipTest("local replay session_rec22 unavailable")
        now_box = [0.0]
        brain = Mock()
        brain.choose_action.side_effect = _collect_only_brain
        bot, win, rd, _ = self._make_bot(
            brain=brain, now_box=now_box, disable_reconcile=True
        )
        taps: list[tuple[float, float]] = []
        for _n, ts, _cat, rgb in frames:
            obs = self.reader.read(rgb)
            now_box[0] = max(now_box[0], ts) if now_box[0] else ts
            win.capture.return_value = (rgb, (0, 0, 608, 1094))
            rd.read.return_value = obs
            before = win.tap.call_count
            _, act, _ = bot.step()
            if win.tap.call_count > before and act.target_point is not None:
                taps.append(act.target_point)

        self.assertEqual(len(taps), 1, f"Expected exactly 1 tap on settled orb, got {taps}")
        self.assertLessEqual(
            _dist_px(taps[0], (0.579, 0.690)),
            15.0,
            f"Expected tap near landed (0.579, 0.690), got {taps[0]}",
        )
        self.assertGreater(
            _dist_px(taps[0], (0.580, 0.649)),
            25.0,
            f"Must NOT tap mid-air falling position (0.580, 0.649), got {taps[0]}",
        )

    def test_t4_m3_r7_purple_orb_sells_safe_1star_then_collects(self) -> None:
        frames = _load_session_keyframes("session_rec22", 1340, 1356, skip_act=True)
        if not frames:
            self.skipTest("local replay session_rec22 unavailable")
        now_box = [0.0]
        brain = RoyaleKingBrain()
        bot, win, rd, _ = self._make_bot(brain=brain, now_box=now_box)
        actions: list[tuple[int, BotAction]] = []
        for n, ts, _cat, rgb in frames:
            obs = self.reader.read(rgb)
            now_box[0] = max(now_box[0], ts) if now_box[0] else ts
            win.capture.return_value = (rgb, (0, 0, 608, 1094))
            rd.read.return_value = obs
            _, act, _ = bot.step()
            actions.append((n, act))

        probe = [(n, a) for n, a in actions if a.kind == K.COLLECT_ORB and n <= 1343]
        sells = [
            (n, a)
            for n, a in actions
            if a.kind == K.SELL_BENCH and "orb" in a.reason.lower()
        ]
        post_sell_collect = [
            (n, a) for n, a in actions if a.kind == K.COLLECT_ORB and n >= 1355
        ]
        self.assertTrue(probe, f"Expected initial probe COLLECT_ORB, got {actions}")
        self.assertTrue(sells, f"Expected SELL_BENCH of safe 1* for blocked orb, got {actions}")
        # First sell must target safe 1* mini_pekka at slot 3 (NOT 2* musketeer at 2, NOT 1* musketeer merge piece at 4).
        self.assertEqual(sells[0][1].bench_slot, 3)
        self.assertTrue(
            post_sell_collect,
            f"Expected COLLECT_ORB immediately once bench slot frees at f1355, got {actions}",
        )
        self.assertLessEqual(_dist_px(post_sell_collect[0][1].target_point, (0.549, 0.644)), 15.0)

    def test_t4_control_m6_r8_green_orb_sells_safe_1star_then_collects(self) -> None:
        frames = _load_session_keyframes("session_rec22", 2510, 2521, skip_act=True)
        if not frames:
            self.skipTest("local replay session_rec22 unavailable")
        now_box = [0.0]
        brain = RoyaleKingBrain()
        bot, win, rd, _ = self._make_bot(brain=brain, now_box=now_box)
        actions: list[tuple[int, BotAction]] = []
        for n, ts, _cat, rgb in frames:
            obs = self.reader.read(rgb)
            now_box[0] = max(now_box[0], ts) if now_box[0] else ts
            win.capture.return_value = (rgb, (0, 0, 608, 1094))
            rd.read.return_value = obs
            _, act, _ = bot.step()
            actions.append((n, act))

        probe = [(n, a) for n, a in actions if a.kind == K.COLLECT_ORB and n <= 2512]
        sells = [
            (n, a)
            for n, a in actions
            if a.kind == K.SELL_BENCH and "orb" in a.reason.lower()
        ]
        post_sell_collect = [
            (n, a) for n, a in actions if a.kind == K.COLLECT_ORB and n >= 2520
        ]
        self.assertTrue(probe, f"Expected initial probe COLLECT_ORB, got {actions}")
        self.assertTrue(sells, f"Expected SELL_BENCH of safe 1* mini_pekka, got {actions}")
        # Only safe 1* is mini_pekka at slot 2 (slots 0/1 are 2*, slot 3 stab_goblin is on board + 2* merge, slot 4 spear_goblin is on board).
        self.assertEqual(sells[0][1].bench_slot, 2)
        self.assertTrue(
            post_sell_collect,
            f"Expected COLLECT_ORB once bench slot frees at f2520, got {actions}",
        )
        self.assertLessEqual(_dist_px(post_sell_collect[0][1].target_point, (0.278, 0.612)), 15.0)

    def test_t5_pending_outcome_popup_frames_and_flicker_never_confirm(self) -> None:
        # Real recorded popup frames: f0797->f0799 and f0228->f0230.
        for sess_name, f_before, f_after, recorded_orb in (
            ("session_rec24", 797, 799, ArenaOrb("blue", (0.606, 0.633), 20.5)),
            ("session_rec23", 228, 230, ArenaOrb("blue", (0.366, 0.706), 29.7)),
        ):
            frs = {
                n: rgb
                for n, _ts, _cat, rgb in _load_session_keyframes(sess_name, f_before, f_after)
            }
            if f_before not in frs or f_after not in frs:
                continue
            obs_before = self.reader.read(frs[f_before])
            obs_after = self.reader.read(frs[f_after])
            if not obs_before.arena_orbs:
                # Vision (A1) now filters out these false blue glows; attach the recorded orb
                # so Pending.outcome is still verified against the real UNIT_POPUP after-frame.
                obs_before = replace(obs_before, arena_orbs=(recorded_orb,))
            pt = obs_before.arena_orbs[0].center
            tx = Pending(1, BotAction(K.COLLECT_ORB, target_point=pt), obs_before, 100.0)
            self.assertNotEqual(
                tx.outcome(obs_after, 100.2),
                "confirmed",
                f"{sess_name} f{f_before}->f{f_after} must NOT confirm on popup",
            )
            self.assertNotEqual(tx.outcome(obs_after, 100.6), "confirmed")

        # Synthetic DEPLOY frame with unit_popup_open=True and arena_orbs=() must NOT confirm.
        orb_a = ArenaOrb("green", (0.45, 0.61), 22.0)
        orb_b = ArenaOrb("purple", (0.72, 0.41), 23.0)
        before = Obs(mode=Mode.DEPLOY, round_number=5, arena_orbs=(orb_a, orb_b))
        tx = Pending(2, BotAction(K.COLLECT_ORB, target_point=orb_a.center), before, 100.0)
        self.assertEqual(
            tx.outcome(replace(before, unit_popup_open=True, arena_orbs=()), 100.2),
            "unchanged",
        )
        # bench_full_banner=True must NOT confirm even if orb momentarily occluded.
        self.assertEqual(
            tx.outcome(replace(before, bench_full_banner=True, arena_orbs=()), 100.2),
            "unchanged",
        )
        # Synthetic 1-frame flicker of an unrelated orb (len 2 -> 1) while targeted orb remains must NOT confirm!
        after_other_flicker = replace(before, arena_orbs=(ArenaOrb("green", (0.452, 0.612), 22.0),))
        self.assertNotEqual(tx.outcome(after_other_flicker, 100.2), "confirmed")
        self.assertNotEqual(tx.outcome(after_other_flicker, 100.6), "confirmed")
        # Positive control: targeted orb genuinely disappears (unrelated orb stays) on clean frame -> confirmed!
        after_collected = replace(before, arena_orbs=(orb_b,))
        self.assertEqual(tx.outcome(after_collected, 100.2), "confirmed")

    def test_t6_stationary_battle_gold_orb_collected_in_deploy(self) -> None:
        frames = _load_session_keyframes("session_rec22", 152, 196, skip_act=True)
        if not frames:
            self.skipTest("local replay session_rec22 unavailable")
        now_box = [0.0]
        brain = Mock()
        brain.choose_action.side_effect = _collect_only_brain
        bot, win, rd, _ = self._make_bot(brain=brain, now_box=now_box)
        deploy_taps: list[tuple[int, tuple[float, float]]] = []
        battle_taps: list[tuple[int, tuple[float, float]]] = []
        for n, ts, _cat, rgb in frames:
            obs = self.reader.read(rgb)
            now_box[0] = max(now_box[0], ts) if now_box[0] else ts
            win.capture.return_value = (rgb, (0, 0, 608, 1094))
            rd.read.return_value = obs
            before = win.tap.call_count
            _, act, _ = bot.step()
            if win.tap.call_count > before and act.target_point is not None:
                if obs.mode == Mode.DEPLOY:
                    deploy_taps.append((n, act.target_point))
                elif obs.mode == Mode.BATTLE:
                    battle_taps.append((n, act.target_point))

        self.assertEqual(battle_taps, [], "Gold orb must not be tapped during BATTLE")
        self.assertTrue(deploy_taps, "Expected carried battle gold orb to be collected in DEPLOY")
        self.assertTrue(
            any(_dist_px(pt, (0.456, 0.597)) <= 15.0 for _n, pt in deploy_taps),
            f"Expected DEPLOY gold orb tap near (0.456, 0.597), got {deploy_taps}",
        )


class TestOrbsDec14Unit(unittest.TestCase):
    def test_brain_never_sells_2star_or_merge_piece_1star_for_blocked_orb(self) -> None:
        brain = RoyaleKingBrain()
        orb = ArenaOrb("purple", (0.55, 0.64), 24.0)

        # Case 1: All bench units are >= 2* -> must NEVER sell any bench unit!
        state_2star = MatchShadowState(
            ruler="dagger_duchess",
            round_number=6,
            team_cap=4,
            board={HexCoord(0, 0): OwnedUnit("knight", 2)},
            bench=[
                OwnedUnit("archer", 2),
                OwnedUnit("bomber", 2),
                OwnedUnit("valkyrie", 2),
                OwnedUnit("mini_pekka", 2),
                OwnedUnit("bandit", 3),
            ],
        )
        state_2star._blocked_full_orbs = (orb,)
        obs_2star = Obs(
            mode=Mode.DEPLOY,
            round_number=6,
            time_left=20,
            elixir=0,
            team_deployed=4,
            team_cap=4,
            bench_slots=tuple(SlotReading(True, u.stars, u.troop_id) for u in state_2star.bench),
        )
        act_2star = brain.choose_action(obs_2star, state_2star)
        self.assertNotEqual(act_2star.kind, K.SELL_BENCH)

        # Case 2: Every 1* on bench is a merge piece (on board, matches 2* on bench, has shop upgrade arrow, or lacks sell_evidence).
        state_merge = MatchShadowState(
            ruler="dagger_duchess",
            round_number=6,
            team_cap=4,
            board={
                HexCoord(0, 0): OwnedUnit("knight", 2),
                HexCoord(0, 1): OwnedUnit("pekka", 1),
            },
            bench=[
                OwnedUnit("musketeer", 2),     # 2*: never sell
                OwnedUnit("musketeer", 1),     # matches 2* musketeer on bench: merge piece
                OwnedUnit("pekka", 1),         # owned on board: merge piece
                OwnedUnit("golden_knight", 1), # shop has_upgrade_arrow=True: merge piece
                OwnedUnit("bomber", 1),        # obs troop_id=None -> lacks sell_evidence
            ],
        )
        state_merge._blocked_full_orbs = (orb,)
        obs_merge = Obs(
            mode=Mode.DEPLOY,
            round_number=6,
            time_left=20,
            elixir=0,
            team_deployed=4,
            team_cap=4,
            shop=(
                ShopOffer(0, "golden_knight", 5, affordable=False, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
            bench_slots=(
                SlotReading(True, 2, "musketeer"),
                SlotReading(True, 1, "musketeer"),
                SlotReading(True, 1, "pekka"),
                SlotReading(True, 1, "golden_knight"),
                SlotReading(True, 1, None),
            ),
        )
        self.assertIsNone(brain._pick_safe_1star_sell_for_orb(obs_merge, state_merge))
        act_merge = brain.choose_action(obs_merge, state_merge)
        self.assertNotIn("orb", act_merge.reason.lower())
        state_merge_no_orb = replace(state_merge)
        state_merge_no_orb._blocked_full_orbs = ()
        self.assertEqual(act_merge, brain.choose_action(obs_merge, state_merge_no_orb))
        # When shop has no affordable-via-liquidation offer either, choose_action never sells at all:
        obs_merge_no_liq = replace(
            obs_merge,
            shop=(
                ShopOffer(0, "golden_knight", 9, affordable=False, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        self.assertNotEqual(brain.choose_action(obs_merge_no_liq, state_merge).kind, K.SELL_BENCH)

        # Case 3: Adding a safe 1* (slot 4 bomber now has sell_evidence) -> sells slot 4 cleanly!
        obs_safe = replace(
            obs_merge_no_liq,
            bench_slots=obs_merge_no_liq.bench_slots[:4] + (SlotReading(True, 1, "bomber"),),
        )
        act_safe = brain.choose_action(obs_safe, state_merge)
        self.assertEqual(act_safe.kind, K.SELL_BENCH)
        self.assertEqual(act_safe.bench_slot, 4)
        self.assertIn("orb", act_safe.reason.lower())

        # Case 4: time_left < 3 -> skips orb-triggered selling even with a safe 1*.
        obs_low_time = replace(obs_safe, time_left=2)
        self.assertIsNone(brain._pick_safe_1star_sell_for_orb(obs_low_time, state_merge))
        act_low_time = brain.choose_action(obs_low_time, state_merge)
        self.assertNotIn("orb", act_low_time.reason.lower())
        self.assertEqual(act_low_time, brain.choose_action(obs_low_time, state_merge_no_orb))

        # Case 5: BATTLE mode -> skips blocked orb (defers to DEPLOY), never sells.
        act_battle = brain.choose_action(replace(obs_safe, mode=Mode.BATTLE), state_merge)
        self.assertNotEqual(act_battle.kind, K.SELL_BENCH)
        self.assertNotEqual(act_battle.kind, K.COLLECT_ORB)

    def test_blocked_full_persists_across_round_transition_and_clears_on_slot_free(self) -> None:
        now = [100.0]
        win, rd = Mock(), Mock()
        win.capture.return_value = (None, (0, 0, 608, 1094))
        win.key_down.return_value = win.manual_input.return_value = False
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state.round_number = 5
        tr.state.team_cap = 4
        tr.state.board = {HexCoord(0, 0): OwnedUnit("knight", 2)}
        tr.state.bench = [
            OwnedUnit("musketeer", 2),
            OwnedUnit("valkyrie", 2),
            OwnedUnit("mini_pekka", 1),
            OwnedUnit("bandit", 2),
            OwnedUnit("archer", 2),
        ]
        bot = MergeTacticsBot(
            window=win,
            reader=rd,
            brain=RoyaleKingBrain(),
            tracker=tr,
            layout=DEFAULT_LAYOUT,
            auto_play_again=False,
            time_fn=lambda: now[0],
            sleep_fn=lambda _: None,
        )
        orb = ArenaOrb("green", (0.45, 0.61), 22.0)

        def step(obs: Obs, dt: float) -> BotAction:
            now[0] += dt
            rd.read.return_value = obs
            return bot.step()[1]

        # BATTLE r5: 2 readings >= 0.2s apart -> 1 probe tap!
        self.assertEqual(step(Obs(mode=Mode.BATTLE, round_number=5, arena_orbs=(orb,)), 0.0).kind, K.WAIT)
        self.assertEqual(step(Obs(mode=Mode.BATTLE, round_number=5, arena_orbs=(orb,)), 0.25).kind, K.COLLECT_ORB)
        # Next frame shows bench_full_banner -> marks orb blocked_full!
        self.assertEqual(
            step(Obs(mode=Mode.BATTLE, round_number=5, bench_full_banner=True, arena_orbs=(orb,)), 0.3).kind,
            K.WAIT,
        )
        # Even after cooldown expires in BATTLE r5, orb stays blocked_full (no 2nd tap!).
        self.assertEqual(step(Obs(mode=Mode.BATTLE, round_number=5, arena_orbs=(orb,)), 3.0).kind, K.WAIT)

        # Round transition BATTLE r5 -> DEPLOY r6 (bench still 5/5): blocked_full MUST NOT reset!
        # Brain skips probe and directly sells safe 1* mini_pekka (slot 2)!
        full_bench_obs = Obs(
            mode=Mode.DEPLOY,
            round_number=6,
            time_left=30,
            elixir=2,
            team_deployed=4,
            team_cap=4,
            board_slots={HexCoord(0, 0): SlotReading(True, 2, "knight")},
            bench_slots=tuple(SlotReading(True, u.stars, u.troop_id) for u in tr.state.bench),
            arena_orbs=(orb,),
        )
        act_deploy = step(full_bench_obs, 4.0)
        self.assertEqual(act_deploy.kind, K.SELL_BENCH)
        self.assertEqual(act_deploy.bench_slot, 2)

        # Once slot 2 is sold (DEPLOY shows 4/5 occupied and elixir rose), blocked_full clears -> COLLECT_ORB!
        freed_slots = list(full_bench_obs.bench_slots)
        freed_slots[2] = SlotReading()
        freed_obs = replace(full_bench_obs, elixir=4, bench_slots=tuple(freed_slots))
        act_collect = step(freed_obs, 0.5)
        self.assertEqual(act_collect.kind, K.COLLECT_ORB)
        self.assertEqual(act_collect.target_point, orb.center)

    def test_post_tap_falling_orb_exempt_from_cooldown_once_settled(self) -> None:
        now = [100.0]
        win, rd, brain = Mock(), Mock(), Mock()
        win.capture.return_value = (None, (0, 0, 608, 1094))
        win.key_down.return_value = win.manual_input.return_value = False
        brain.choose_action.side_effect = _collect_only_brain
        tr = ShadowStateTracker(ruler="dagger_duchess")
        bot = MergeTacticsBot(
            window=win,
            reader=rd,
            brain=brain,
            tracker=tr,
            layout=DEFAULT_LAYOUT,
            auto_play_again=False,
            time_fn=lambda: now[0],
            sleep_fn=lambda _: None,
        )

        def step(obs: Obs, dt: float) -> BotAction:
            now[0] += dt
            rd.read.return_value = obs
            return bot.step()[1]

        # Tap an orb at spawn height (0.580, 0.649) in DEPLOY (immediate tap).
        spawn_orb = ArenaOrb("blue", (0.580, 0.649), 25.0)
        self.assertEqual(step(Obs(mode=Mode.DEPLOY, round_number=1, arena_orbs=(spawn_orb,)), 0.0).kind, K.COLLECT_ORB)
        # 0.3s later (well inside 2.5s cooldown), same-color orb landed 45 px below at (0.579, 0.690).
        landed_orb = ArenaOrb("blue", (0.579, 0.690), 26.0)
        # In BATTLE: waits 1 settle reading (>= 0.2s, <= 6px), then taps IMMEDIATELY at t=100.55 (< 102.5s cooldown!).
        self.assertEqual(step(Obs(mode=Mode.BATTLE, round_number=1, arena_orbs=(landed_orb,)), 0.30).kind, K.WAIT)
        act_landed = step(Obs(mode=Mode.BATTLE, round_number=1, arena_orbs=(landed_orb,)), 0.25)
        self.assertEqual(act_landed.kind, K.COLLECT_ORB)
        self.assertEqual(act_landed.target_point, landed_orb.center)


if __name__ == "__main__":
    unittest.main()
