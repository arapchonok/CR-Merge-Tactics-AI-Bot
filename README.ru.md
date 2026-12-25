# CR Merge Tactics AI Bot

[English](README.md)

Бот для режима Merge Tactics в Clash Royale (12-й сезон). Читает окно игры, планирует покупки и просчитывает бои заранее.

**Результат:** поднимается до Diamond (3000 кубков). Выше пока не пробовали.

## Запуск

Нужны Windows, Python 3, [Go](https://go.dev/dl/) и Clash Royale, открытый в окне на компьютере.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
go build -C tools/planner -trimpath -ldflags "-s -w" -o ../../assets/planner.exe .
go build -C tools/fastfight -trimpath -ldflags "-s -w" -o ../../assets/fastfight.exe .
```

```powershell
.\.venv\Scripts\python.exe mt_bot.py check-window     # видно ли окно игры
.\.venv\Scripts\python.exe mt_bot.py observe          # показывает решения, но не нажимает
.\.venv\Scripts\python.exe mt_bot.py play             # играет
```

`[` или `F8` запускает бота и ставит на паузу, `]` или `F9` останавливает. Лучше всего он играет за Dagger Duchess.

> Автоматизация нарушает правила Supercell, за неё могут заблокировать аккаунт.

## Без игры

```powershell
.\.venv\Scripts\python.exe -B -m tools.live_league --games 20            # матчи против записанных досок
.\.venv\Scripts\python.exe mt_bot.py audit-video match.mp4               # разбор своей записи
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .            # тесты
```

Тесты, которым нужны записи игры, пропускаются. Тесты скорости могут упасть на загруженном компьютере, а `test_never_buys_what_it_cannot_pay_for` не проходит, это известно.

## Код

| Часть | Файлы |
|---|---|
| Чтение экрана | `mt_vision.py`, `mt_rival_reader.py` |
| Решения | `mt_brain.py`, `mt_planner.py`, `mt_lookahead.py`, `mt_last_look.py` |
| Движок боя | `mt_combat.py` и его копия на Go `tools/fastfight` (менять нужно обе) |
| Живая игра | `mt_bot.py`, `mt_actions.py`, `live_window.py` |

**Главная слабость:** движок завышает наши шансы в поздних раундах, поэтому в лиге результаты лучше, чем в настоящей игре. Подробности и идеи для улучшений: [docs/MATCH_PLANNER.md](docs/MATCH_PLANNER.md) (на английском). Пул-реквесты приветствуются.

## Лицензия

Код распространяется под MIT. Названия и картинки игры принадлежат Supercell, лицензия на них не действует. Проект неофициальный и не одобрен Supercell. Характеристики юнитов взяты с mergetactics.gg (спасибо!)

