# CR Merge Tactics AI Bot

[Русский](README.ru.md)

A bot for the Merge Tactics mode of Clash Royale (Season 12). It reads the game window, plans purchases and simulates fights before they happen.

**Result:** it climbs to Diamond (3000 trophies). Higher has not been tried yet.

## Run

You need Windows, Python 3, [Go](https://go.dev/dl/) and Clash Royale open in a window on the computer.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
go build -C tools/planner -trimpath -ldflags "-s -w" -o ../../assets/planner.exe .
go build -C tools/fastfight -trimpath -ldflags "-s -w" -o ../../assets/fastfight.exe .
```

```powershell
.\.venv\Scripts\python.exe mt_bot.py check-window     # is the game window found?
.\.venv\Scripts\python.exe mt_bot.py observe          # shows its decisions, never clicks
.\.venv\Scripts\python.exe mt_bot.py play             # plays
```

`[` or `F8` starts and pauses the bot, `]` or `F9` stops it. Dagger Duchess is the best supported ruler.

> Automating the game breaks Supercell's terms of service and can get an account banned.

## Without the game

```powershell
.\.venv\Scripts\python.exe -B -m tools.live_league --games 20            # matches against recorded boards
.\.venv\Scripts\python.exe mt_bot.py audit-video match.mp4               # reads your own recording
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .            # tests
```

Tests that need game recordings are skipped. Speed tests can fail on a busy computer, and `test_never_buys_what_it_cannot_pay_for` is a known failure.

## Code

| Part | Files |
|---|---|
| Screen reading | `mt_vision.py`, `mt_rival_reader.py` |
| Decisions | `mt_brain.py`, `mt_planner.py`, `mt_lookahead.py`, `mt_last_look.py` |
| Fight engine | `mt_combat.py` and its Go twin `tools/fastfight` (change both) |
| Live loop | `mt_bot.py`, `mt_actions.py`, `live_window.py` |

**Main weakness:** the engine overrates our side in late rounds, so league results are better than real ones. Details and ideas for improvements are in [docs/MATCH_PLANNER.md](docs/MATCH_PLANNER.md). Pull requests are welcome.

## License

The code is MIT. Game names and images belong to Supercell and are not covered by it. This project is unofficial and not endorsed by Supercell. Unit statistics come from mergetactics.gg (thx!)
