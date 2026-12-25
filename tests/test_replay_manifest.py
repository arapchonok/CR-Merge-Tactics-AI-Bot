"""Read-only, entirely synthetic tests except the optional local data smoke test."""
from pathlib import Path
import json
import unittest
from unittest.mock import patch

from tools import replay_manifest as rm


def sample():
    own = {"0,1": {"troop_id": "knight", "stars": 2, "item_id": "dagger"}}
    def event(kind, rnd, **data):
        return dict(event=kind, round=rnd, match_generation=5, **data)

    def image(number, rnd, category, **extra):
        file = f"frames/f{number:04d}_m5_r{rnd}_{category}.jpg"
        return event("keyframe", rnd, file=file, category=category, saved=True, **extra)

    def start(rnd, clock):
        return event("round_start", rnd, mono_ts=clock, hp=10, rules_version=rm.VERSION)

    def battle(number, rnd, clock):
        return image(number, rnd, "battle_start", mono_ts=clock, next_opponent_slot=1)

    data = [start(1, 1), battle(1, 1, 2),
            event("round_outcome", 2, mono_ts=3, prev_round=1, prev_round_board=own,
                  battle_start_mono_ts=2.00002, next_opponent_slot=1, hp_before=10,
                  hp_after=10, hp_delta=0, rules_version=rm.VERSION, outcome="unknown"),
            start(2, 3), image(2, 2, "deploy"), battle(3, 2, 5),
            event("match_end", 2, mono_ts=7, place=1, hp=10,
                  terminal_combat=dict(battle_start_mono_ts=5, next_opponent_slot=1,
                                       prev_round_board=own, scouted_enemy_board=own)),
            image(4, 2, "post_match")]
    name, after = data[1]["file"], data[4]["file"]
    evidence = dict(own_slot_before=0, own_slot_after=1, enemy_slot_before=1,
                    enemy_slot_after=3, hp_before=10, hp_after=10,
                    enemy_hp_before=10, enemy_hp_after=8,
                    identity_method="visible_name_and_ruler", after=after,
                    sha256={s: rm.digest(jpeg(s)) for s in (name, after)})
    review = dict(frame=name, record_sha256=rm.digest(rm.canonical(data[2])),
                  evidence=evidence, outcome="win", enemy_ruler="royale_king",
                  board={"3,2": {"troop_id": "archer", "stars": 1}},
                  own_levels={"0,1": 11}, enemy_levels={"3,2": None})
    return data, review


def jpeg(name):
    # Envelope stub; these tests exercise provenance, not image decoding.
    return b"\xff\xd8" + name.encode("ascii") + b"\xff\xd9"


def run_fixture(data, review=None, session=rm.DEV, prior=None):
    raw = b"\n".join(map(rm.canonical, data))
    def read(base, name):
        return raw if name == "telemetry.jsonl" else jpeg(name)
    labels = {f"{session}/5/1": review} if review else {}
    with patch.object(rm, "read_file", read):
        return rm.index_session(Path(session), labels, prior)


class ManifestTests(unittest.TestCase):
    def test_terminal_is_a_snapshot_not_a_win(self):
        data, _ = sample()
        counts, rows, _, accepted = run_fixture(data)
        self.assertEqual((counts["starts"], counts["terminals"], counts["paired_frames"]), (2, 1, 2))
        self.assertFalse(accepted)
        self.assertEqual(rows[1]["tier"], "terminal_snapshot_only")
        self.assertEqual(rows[1]["recorded_placement"], 1)
        self.assertTrue(rows[1]["snapshot"]["prev_round_board"])
        self.assertNotIn("outcome", rows[1])
        self.assertEqual(rows[0]["tier"], "unreviewed")

    def test_changed_slot_validated_visual_pair_and_separate_level(self):
        data, label = sample()
        _, _, _, accepted = run_fixture(data, label)
        self.assertEqual(len(accepted), 1)
        r = accepted[0]
        self.assertIsNone(rm.training_rejection(r))
        self.assertEqual(r["outcome"], "win")
        self.assertEqual(r["prev_round_board"]["0,1"]["stars"], 2)
        self.assertEqual(r["observations"]["own"]["0,1"]["printed_level"], 11)
        self.assertIsNone(r["observations"]["enemy"]["3,2"]["printed_level"])
        self.assertEqual(r["observations"]["enemy"]["3,2"]["item_source"], "unknown")

    def test_no_slot_only_or_no_damage_wins(self):
        for key, value in [("identity_method", "same_slot"), ("enemy_hp_after", 10),
                           ("enemy_slot_before", 2), ("enemy_slot_after", 1),
                           ("after", "frames/f0003_m5_r2_battle_start.jpg")]:
            with self.subTest(field=key):
                data, label = sample()
                label["evidence"][key] = value
                with self.assertRaises(ValueError):
                    run_fixture(data, label)

    def test_false_resets_not_stitched(self):
        data, _ = sample()
        for e in data[:3]:
            e["match_generation"] = 4
        data[1]["file"] = data[1]["file"].replace("_m5_", "_m4_")
        _, rows, quarantine, _ = run_fixture(data)
        self.assertEqual(len(rows), 1)
        self.assertEqual(quarantine[0]["reason"], "no_match_end")
        self.assertEqual(quarantine[0]["sample_id"], rm.DEV + "/4/1")

    def test_sealed_no_labels_or_features(self):
        data, label = sample()
        stats, rows, _, accepted = run_fixture(data, session=rm.SEALED)
        self.assertEqual(stats["tiers"], {"sealed": 2})
        self.assertFalse(accepted)
        for row in rows:
            self.assertEqual(set(row), {"sample_id", "start_line", "assisted", "battle_start",
                                        "result_line", "kind", "after", "issues", "tier"})
        with self.assertRaises(ValueError):
            run_fixture(data, label, session=rm.SEALED)

    def test_assisted_anywhere_disqualifies_entire_match(self):
        data, review = sample()
        data[-1]["manual"] = True
        stats, *_ = run_fixture(data)
        self.assertEqual(stats["assisted"], 2)
        with self.assertRaises(ValueError):
            run_fixture(data, review)

    def test_occlusion_preserves_observation_not_board_label(self):
        data, review = sample()
        review["board_review"] = "covered by banner"
        _, rows, _, accepted = run_fixture(data, review)
        self.assertEqual(rows[0]["tier"], "visual_result_only")
        self.assertFalse(accepted)

    def test_drift_unsafe_paths_and_duplicates_fail_closed(self):
        for mode in ("hash", "clock", "path", "prior", "duplicate", "stale_board", "levels"):
            with self.subTest(mode=mode):
                data, label = sample()
                if mode == "hash":
                    label["evidence"]["sha256"][label["frame"]] = "0" * 64
                if mode == "clock":
                    data[1]["mono_ts"] -= 0.1
                if mode == "path":
                    data[1]["file"] = "../other.jpg"
                if mode == "prior":
                    label["prior_sha256"] = "0" * 64
                if mode == "duplicate":
                    data.insert(1, data[1])
                if mode == "stale_board":
                    data[2]["prev_round_board"]["0,1"]["stars"] = 3
                if mode == "levels":
                    label["enemy_levels"] = {"3,1": 13}
                with self.assertRaises(ValueError):
                    run_fixture(data, label)

    def test_gap_cannot_reuse_later_frame(self):
        data, _ = sample()
        data[2]["round"] = 3
        _, rows, _, _ = run_fixture(data)
        self.assertIn("round_gap", rows[0]["issues"])
        self.assertIsNone(rows[0]["after"])

    @unittest.skipUnless(all((rm.ROOT / "runs/flight_recorder" / s / "telemetry.jsonl").exists()
                             for s in (rm.DEV, rm.SEALED)), "Local recordings unavailable")
    def test_real_session_invariants_and_rebuild(self):
        m, p = rm.build()
        self.assertEqual((m, p), rm.build())
        self.assertEqual([len(p[f].splitlines()) for f in (
            "dev.evidence.jsonl", "sealed.index.jsonl", "quarantine.jsonl")], [100, 50, 14])
        accepted = [json.loads(line) for line in p["dev.verified.jsonl"].splitlines()]
        self.assertTrue(all(not rm.training_rejection(r) and r["session"] == rm.DEV
                            for r in accepted))
        self.assertNotIn(rm.DEV + "/9/2", {x["sample_id"] for x in accepted})
        self.assertEqual([len({r["sample_id"] for r in accepted if r["annotation_source"] == t})
                          for t in ("prior_rechecked", "new_visual_pair")], [9, 4])


if __name__ == "__main__":
    unittest.main()
