# Match planner, last look and the league

How the bot decides, how it was measured and what is still wrong. The numbers are from December 2026 (Season 12, ruler Dagger Duchess).

## Decisions

- **Purchases** (`mt_planner.py`). A small value network estimates the trophies of the whole match from the team, elixir, round, time, health of all players, quests and the kept shop. It compares every legal purchase, sale and stopping, and picks quest rewards.
- **Lookahead** (`mt_lookahead.py`, `tools/planner`). Up to six of the network's best moves are played on to the end of the shopping phase, up to 256 times each with random shops. The move that leaves the strongest team on average wins.
- **Third star.** A card that completes a 3★ or 4★ is always taken when it can be paid for without a sale. Played out in the match model, it beat the network's favourite at every gap between the two estimates.
- **Last look** (`mt_last_look.py`, `mt_fast_fight.py`). Shortly before the fight the full engine searches item carriers and up to four formation moves. Units stay in their usual rows, and the bot leaves the formation alone for the round once the player has moved a unit.

## Fight engine

The rules exist twice: `mt_combat.py` (Python) and `tools/fastfight/main.go` (Go, about 160 times faster).
**Change both together and rebuild.** With the same seed they must give the same fight. If the check at start-up fails, the bot falls back to Python.
Health, damage and hit speed come from mergetactics.gg and are not fitted per unit.

Most units need N normal hits before an ability, and the ability then takes 1.2 to 3 seconds. Leaving that out made fights far too short and overrated expensive units.

## League

`mt_field_env.py` seats the bot against three rivals who play recorded boards (`assets/field_s12.json`).
`tools/live_league.py` runs the whole live bot in it, with gestures and screen delays. `tools/ab_field.py` compares two variants on the same seeds:

```powershell
.\.venv\Scripts\python.exe -B -m tools.live_league --games 20
.\.venv\Scripts\python.exe -B -m tools.ab_field --split all --games 200 --arm "base:values=170,purchase_planner=1,planner_quests=1,last_look=1" --arm "new:values=170,purchase_planner=1,planner_quests=1,last_look=1,wide_sales=1,lookahead=1"
```

| League, 600 pairs | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| planner and last look | 54.0% | 26.2% | 15.5% | 4.3% |
| with sales from the field | 60.8% | 23.5% | 12.5% | 3.2% |
| with sales and lookahead | 67.7% | 18.2% | 10.7% | 3.5% |

## Open problems

**League results do not carry over to real matches.** In real matches the last version came first about one time in five, not two times in three.
The league fights with the bot's own engine, so it cannot see that engine's mistakes. Good places to help:

- **Late rounds.** From round 6 the engine expected about two wins in three, and one in three was won. Card levels explain part of it.
- **Formation.** The gain the engine sees in a formation hardly predicts recorded results. Changing movement speed or the retarget delay did not help. Comparing unit positions with recordings is the next step.
- **Boss Bandit.** Rivals with a 3★ or better won almost all recorded rounds, while the engine expects about half. Her retreat used to be blocked by her own shield. That is fixed, but most of the gap is unexplained.
- **Rivals.** In the league they do not react to the bot, and their benches are unknown.

When comparing two win chances, simulate at least 600 fights per board. With 64, three quarters of the spread was noise.

## Switches

Set an environment variable to `0` to turn a part off.

| Variable | Part |
|---|---|
| `MT_PLANNER` | match planner, back to the older shop rules |
| `MT_BOARD_VALUES` | learned unit and trait values |
| `MT_LOOKAHEAD` | playing purchases on |
| `MT_WIDE_SALES` | selling 3★ units and item carriers from the field |
| `MT_LAST_LOOK` | item carrier and formation search |
| `MT_FAST_FIGHT` | Go fight engine |
| `MT_FIGHT_TEMPO` | measured fight tempo |
