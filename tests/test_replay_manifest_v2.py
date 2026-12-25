"""Synthetic negative controls plus an optional, read-only development smoke test."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import replay_manifest_v2 as v2

rm = v2.rm


def case():
    start = dict(event="round_start", hp=4, _line=1)
    first, last = "frames/f0001_m5_r3_battle_start.jpg", "frames/f0002_m5_r3_orb.jpg"
    end = dict(event="match_end", _line=6, place=1, mono_ts=8, terminal_combat={})
    frames = {
        first: dict(event="keyframe", file=first, category="battle_start", match_generation=5,
                    round=3, saved=True, mono_ts=2, _line=2),
        last: dict(event="keyframe", file=last, category="orb", match_generation=5,
                   round=3, saved=True, mono_ts=6, _line=5)}
    row = dict(sample_id=rm.DEV + "/5/3", kind="terminal", assisted=False, issues=[],
               rules_version=rm.VERSION, result_line=6, start_line=1, snapshot=dict(next_opponent_slot=1),
               battle_start=dict(file=first, sha256="1"*64, line=2))
    ev = dict(identity_method=v2.IDENTITY, own_slot_before=2, own_slot_after=0,
              enemy_slot_before=1, enemy_slot_after=1, hp_before=4, hp_after=None,
              enemy_hp_before=7, enemy_hp_after=None, own_banner="LOSE", enemy_banner="WIN",
              after=last, sha256={first: "1"*64, last: rm.digest(jpeg())})
    review = dict(frame=first, evidence=ev, outcome="loss", review_note="manual",
                  record_sha256=rm.digest(rm.canonical({k: v for k, v in end.items() if k != "_line"})))
    return row, review, frames, start, end


def jpeg():
    return b"\xff\xd8badge\xff\xd9"


def run_fixture(*args):
    with patch.object(rm, "read_file", return_value=jpeg()):
        return v2.terminal(Path(rm.DEV), *args)


class DeltaTests(unittest.TestCase):
    def test_terminal_not_inferred_from_placement(self):
        audit = run_fixture(*case())
        self.assertEqual(audit["outcome"], "loss")  # synthetic raw placement says first
        self.assertEqual(audit["tier"], "banner_only")
        self.assertNotIn("place", audit)
        self.assertIsNone(audit["hp_after"])
        self.assertNotIn("hp_delta", audit)
        self.assertNotIn("battle_enemy_board", audit)
        self.assertNotEqual(audit["event"], "round_outcome")

    def test_no_badges_stays_unknown(self):
        values = case()
        rv = values[1]
        rv["evidence"].update(own_banner=None, enemy_banner=None)
        with self.assertRaises(ValueError):
            run_fixture(*values)
        rv["outcome"] = None
        self.assertEqual(run_fixture(*values)["tier"], "unknown")

    def test_postmatch_wrong_round_and_corrupt_hash(self):
        for fault in ("post_match", "wrong_rnd", "stale", "bad_hash", "bad_record", "manual", "bad_clock"):
            row, rv, frames, start, end = case()
            f = frames[rv["evidence"]["after"]]
            if fault == "post_match":
                f["category"] = "post_match"
            if fault == "wrong_rnd":
                f["round"] = 1
            if fault == "stale":
                f["_line"] = row["result_line"] + 1
            if fault == "bad_hash":
                rv["evidence"]["sha256"][f["file"]] = "0"*64
            if fault == "bad_record":
                end["place"] = 2
            if fault == "manual":
                row["assisted"] = True
            if fault == "bad_clock":
                f["mono_ts"] = 8.5
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                run_fixture(row, rv, frames, start, end)

    def test_no_imputed_hp_ambiguous_names_or_partial_wins(self):
        for key, value in [("hp_after", 0), ("enemy_hp_after", 1), ("hp_before", True),
                           ("own_slot_after", 1), ("own_slot_before", -1), ("enemy_slot_before", 0),
                           ("identity_method", "slot"), ("own_banner", None), ("own_banner", "WIN")]:
            args = case()
            args[1]["evidence"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                run_fixture(*args)

    def test_ocr_conflict_kept_but_no_board_acceptance(self):
        args = case()
        args[3]["hp"] = 1
        self.assertTrue(run_fixture(*args)["hp_conflict"])
        args[1]["board"] = {}
        with self.assertRaises(ValueError):
            run_fixture(*args)

    def test_exclude_duplicate_and_holdout_ids(self):
        key = rm.DEV + "/5/3"
        rows = {key: case()[0]}
        labels = dict(version=2, session=rm.DEV, transitions={}, terminals={key: {}}, rejected={})
        v2.verify_split(labels, rows, set())
        for change in (dict(session=rm.SEALED), dict(transitions={key: {}}),
                       dict(terminals={}), dict(rejected={rm.SEALED + "/5/3": {}})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                v2.verify_split({**labels, **change}, rows, set())
        with self.assertRaises(ValueError):
            v2.verify_split(labels, rows, {key})
        with self.assertRaises(ValueError):
            json.loads('{"name":1,"name":2}', object_pairs_hook=v2.unique)

    def test_support_cannot_come_from_wrong_rival_or_other_round(self):
        row, rv, frames, *_ = case()
        row["start_line"] = 0
        name = "frames/f0000_m5_r3_scout_enemy_item.jpg"
        frames[name] = dict(event="keyframe", category="scout_enemy_item", file=name,
                            saved=True, opponent_slot=1, match_generation=5, round=3, _line=1)
        support = "frames/f0003_m5_r3_battle.jpg"
        frames[support] = dict(event="keyframe", category="battle", file=support,
                               saved=True, match_generation=5, round=3, _line=3)
        base = Path(rm.DEV)
        with patch.object(rm, "read_file", side_effect=lambda _, f: b"\xff\xd8" + f.encode() + b"\xff\xd9"):
            rv["support"] = [rm.frame_ref(base, frames[n], 5, 3) for n in (name, support)]
            v2.validate_support(base, row, rv, frames)
            for field, value in (("opponent_slot", 0), ("round", 2), ("_line", 4)):
                wrong = deepcopy(frames)
                wrong[name][field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    v2.validate_support(base, row, rv, wrong)
            rv["support"][1]["sha256"] = "wrong"
            with self.assertRaises(ValueError):
                v2.validate_support(base, row, rv, frames)

    def test_unknown_item_and_printed_level_preserved(self):
        row, rv, *_ = case()
        own = row["snapshot"]["prev_round_board"] = {"3,1": dict(troop_id="archer", stars=2)}
        rv.update(board_method="manual_start_and_adjacent_frames", enemy_ruler="ronin",
                  own_board_sha256=rm.digest(rm.canonical(own)), own_levels={"3,1": 14},
                  board={"0,1": dict(troop_id="knight", stars=1, has_item=True)},
                  enemy_levels={"0,1": None}, board_note="visible gear", support=[])
        got = v2.boards(row, rv)
        self.assertEqual(got["unresolved_items"], ["enemy:0,1"])
        self.assertIsNone(got["observations"]["enemy"]["0,1"]["printed_level"])
        for field, value in (("troop_id", "not_a_unit"), ("stars", 0), ("stars", True), ("item_id", "made_up")):
            wrong = deepcopy(rv)
            wrong["board"]["0,1"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                v2.boards(row, wrong)

    @unittest.skipUnless((v2.BASE / "telemetry.jsonl").is_file() and (v2.V1 / "dev.verified.jsonl").is_file(),
                         "No local development data")
    def test_local_delta_and_terminal_invariants(self):
        original = rm.read_file

        def guarded(base, name):
            self.assertIn(base, {v2.BASE, v2.V1})
            self.assertNotIn(rm.SEALED, name)
            return original(base, name)

        with patch.object(rm, "read_file", side_effect=guarded):
            manifest, data = v2.build()
            self.assertEqual((manifest, data), v2.build())
        self.assertEqual(manifest["by_source"], {"new_visual_pair": 10, "corrected_prior": 1})
        self.assertEqual(manifest["dev_distinct_transitions"], 24)
        self.assertEqual(manifest["terminal_badges"], {"win": 2, "loss": 9, "unknown": 2})
        self.assertEqual(manifest["terminal_tiers"], {"unknown": 2, "banner_only": 10, "banner_and_board": 1})
        self.assertEqual(manifest["rejected"], 26)
        tables = {n: [json.loads(s) for s in b.splitlines()] for n, b in data.items()}
        fights = tables["dev.delta.jsonl"]
        self.assertTrue(all(not rm.training_rejection(f) for f in fights))
        correction, = [f for f in fights if f["annotation_source"] == "corrected_prior"]
        self.assertEqual(correction["sample_id"], rm.DEV + "/9/2")
        self.assertEqual({k: u["troop_id"] for k, u in correction["battle_enemy_board"].items()},
                         {"0,2": "elixir_collector", "1,1": "valkyrie", "1,2": "knight", "3,2": "princess"})
        full, = [t for t in tables["dev.terminals.jsonl"] if t["tier"] == "banner_and_board"]
        self.assertEqual(full["sample_id"], rm.DEV + "/12/3")
        self.assertEqual(full["outcome"], "loss")
        self.assertIn("f4359_", full["observations"]["enemy"]["0,2"]["corroborating_frame"])
        self.assertTrue(all(t["hp_after"] is None for t in tables["dev.terminals.jsonl"]))
        self.assertEqual({n: rm.digest(b) for n, b in data.items()}, manifest["files"])


if __name__ == "__main__":
    unittest.main()
