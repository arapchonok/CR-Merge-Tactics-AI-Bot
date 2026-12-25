"""Make a local review queue from complete, unassisted FlightRecorder matches.

This is a diagnostic sample, never a set of training labels. It prioritizes third-place
eliminations, late rounds and lost HP. The review files do not contain training boards.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

from tools.combat_data import assisted_matches
from tools.combat_data_v3 import DEFAULT_LABEL_PATHS, is_sealed_holdout, load_merged_labels
from tools.duchess import LOGS, ROOT, records
from tools.hp_frames import verified_transitions


def _frame(session, event):
    raw = event.get("file")
    if not raw or event.get("saved") is False:
        return None
    path = (session / raw).resolve()
    if (path.is_relative_to((session / "frames").resolve()) and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and path.is_file()):
        return path.relative_to(session.resolve()).as_posix()
    return None


def _star_changes(scout, frame):
    # The battle recognizer may reuse an ID from scouting. These are review hints,
    # never proof of a merge or of an OCR error.
    a = scout.get("scouted_board") or {}
    b = frame.get("enemy_board_battle") or {}
    changes = []
    compared = 0
    for cell in sorted(a.keys() & b.keys()):
        u, v = a[cell], b[cell]
        if not isinstance(u, dict) or not isinstance(v, dict):
            continue
        if not u.get("troop_id") or u["troop_id"] == "unknown" or u["troop_id"] != v.get("troop_id"):
            continue
        if not all(t.get("stars") in (1, 2, 3, 4) for t in (u, v)):
            continue
        compared += 1
        if u["stars"] != v["stars"]:
            changes.append(f'{u["troop_id"]} {u["stars"]}→{v["stars"]}★')
    return compared, changes


def session_queue(session, min_round=5):
    """Use one unambiguous battle-start image per match and round, including terminal fights."""
    if is_sealed_holdout(session.name):
        return []
    events = list(records(session))
    manual = {gen for _, gen in assisted_matches(events, session.name)}
    ends, outcomes, frames, forecasts = {}, {}, defaultdict(list), {}
    scouts = {}
    for e in events:
        gen, rnd = e.get("match_generation"), e.get("round")
        if type(gen) is not int or type(rnd) is not int or gen in manual:
            continue
        if e["event"] == "match_end" and e.get("placement_signal") != "play_again_after_leave":
            if e.get("place") in (1, 2, 3, 4) and e.get("ruler") == "dagger_duchess":
                ends[gen] = e
        elif e["event"] == "round_outcome" and e.get("prev_round") == rnd - 1:
            outcomes[gen, rnd-1] = e
        elif e["event"] == "keyframe" and e.get("category") == "scout_enemy_item":
            if e.get("opponent_slot") is not None:
                scouts[gen, rnd, e["opponent_slot"]] = e
        elif e["event"] == "keyframe" and e.get("category") == "battle_start":
            path = _frame(session, e)
            if path:
                frames[gen, rnd].append((path, e, scouts.get((gen, rnd, e.get("next_opponent_slot")), {})))
        elif e["event"] == "win_forecast":
            if e.get("phase") == "final" or (gen, rnd) not in forecasts:
                forecasts[gen, rnd] = e
    settled = verified_transitions(session, allow_read=False)
    rows = []
    for key, images in frames.items():
        gen, rnd = key
        end = ends.get(gen)
        if not end or rnd < min_round or rnd > end["round"] or len(images) != 1:
            continue
        terminal = rnd == end["round"]
        path, frame, scout = images[0]
        compared, changes = _star_changes(scout, frame)
        record = (end.get("terminal_combat") if terminal else outcomes.get(key)) or {}
        if not record or (not record.get("prev_round_board") and not (terminal and end.get("board"))):
            continue
        target = frame.get("next_opponent_slot")
        fc = forecasts.get(key, {})
        probability = None
        if target is not None and fc.get("opponent_slot") == target:
            probability = fc.get("p_cal") if fc.get("p_cal") is not None else fc.get("p_win")
        before, after = settled.get(key, (record.get("hp_before"), record.get("hp_after")))
        if terminal:
            before, after = end.get("hp"), None
        lost = before-after if type(before) is int and type(after) is int and 0 <= after <= before else None
        rows.append(dict(sample_id=f"{session.name}/{gen}/{rnd}", frame=path, round=rnd, place=end["place"],
                         scout=_frame(session, scout), compared=compared, star_changes=changes,
                         terminal=terminal, hp_before=before, hp_after=after, hp_drop=lost,
                         hp_verified=not terminal and key in settled, forecast=probability))
    return rows


def priority(row):
    return (not (row["terminal"] and row["place"] == 3), not bool(row["hp_drop"]),
            not row["terminal"], -row["round"], -(row["forecast"] or 0), row["sample_id"])


def write_review(rows, sessions, out, logs=LOGS):
    out.mkdir(exist_ok=True, parents=True)
    (out / "queue.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    body = []
    for row in rows:
        sid = row["sample_id"]
        folder = logs / sid.split("/")[0]
        path = quote(Path(os.path.relpath(folder / row["frame"], out)).as_posix())
        scout = "—"
        if row["scout"]:
            link = quote(Path(os.path.relpath(folder / row["scout"], out)).as_posix())
            scout = f'<a href="{link}" target="_blank">Разведка</a>'
        diff = escape(", ".join(row["star_changes"]))
        if row["terminal"]:
            label = "Финал матча"
        elif row["hp_drop"] is None:
            label = "Проверить HP"
        else:
            label = f'HP {row["hp_before"]} → {row["hp_after"]}' + ("" if row["hp_verified"] else " (лог)")
        p = row["forecast"]
        pred = "—" if p is None else f"{p:.0%}"
        body.append(f'<tr><td><a href="{path}" target="_blank">{escape(sid)}</a></td>'
                    f'<td>{row["place"]}</td><td>{label}</td><td>{pred}</td><td>{scout}<br>{diff}</td></tr>')
    page = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Разбор боёв Duchess</title>
<style>body{{margin:3rem auto;max-width:920px;font:16px/1.5 system-ui;color:#17283c}}
table{{width:100%;border-collapse:collapse;text-align:left}}td,th{{padding:8px 12px;border-bottom:1px solid #dfe4eb}}
th{{position:sticky;top:0;background:#e6eef7}}a{{color:#125799}}tr:hover{{background:#edf5ff}}</style>
<h1>Разбор боёв Duchess</h1><p>Кадров для проверки — {len(rows)}. Сессий в выборке — {len(sessions)}.
Сначала идут последние бои матчей с третьим местом, затем раунды с потерей HP.</p>
<p>Откройте кадр и сверьте обе армии, звёзды и предметы до движения.
Неизменное здоровье допускает ничью. Место относится ко всему матчу.
В таблице показаны только прогнозы с совпавшим слотом соперника. Эти строки ещё не размечены.</p>
<p>Звёзды сравниваются у юнитов с одинаковым распознанным именем на той же клетке.
При расхождении проверьте оба кадра. Возможны слияние, замена или ошибка распознавания.</p>
<table><thead><tr><th>Кадр · сессия / матч / раунд</th><th>Место</th><th>Событие</th><th>Прогноз</th><th>Перед боем</th></tr></thead>
<tbody>{''.join(body)}</tbody></table></html>"""
    (out / "review.html").write_text(page, encoding="utf-8")


def write_annotations(labels, out, logs=LOGS):
    """Make each adjudication traceable to the original frames without copying images."""
    out.mkdir(exist_ok=True, parents=True)
    body = []
    methods = {"terminal_placement": "Конец матча", "settled_hp": "Потеря HP",
               "surviving_allies_and_no_enemy_troops": "Выжившие на поле"}
    captions = {"scout":"Разведка","pre":"Подготовка","frame":"Старт","last":"Конец","after":"Следующий раунд"}
    def roster(board):
        cells = []
        for rc,u in sorted(board.items()):
            item = u.get("item_id") or ("?" if u.get("has_item") else "")
            name = escape(u["troop_id"].replace("_"," "))
            cells.append(f'{escape(rc)} · {name} {u["stars"]}★' + (" · "+escape(item) if item else ""))
        return "<br>".join(cells)
    for sid, row in labels.items():
        folder = logs / sid.split("/")[0]
        ev = row["evidence"]
        links = []
        for key,title in captions.items():
            if ev.get(key):
                rel = quote(Path(os.path.relpath(folder/ev[key], out)).as_posix())
                links.append(f'<a href="{rel}" target="_blank">{title}</a>')
        win = row["outcome"] == "win"
        result = "Победа" if win else "Поражение"
        check = " · предмет неизвестен" if ev["unidentified_items"] else ""
        ruler = escape(row.get("enemy_ruler") or "правитель неизвестен")
        body.append(f"""<tr data-result="{row['outcome']}" data-item="{int(bool(check))}">
<td><b>№ {ev['queue_index']}</b><br>{escape(sid.replace('session_', ''))}<p>{' · '.join(links)}</p></td>
<td><strong>{result}</strong><br>{methods[ev['method']]}<br>HP {ev['hp_before']} → {ev['hp_after']}
<br>{ruler}{check}</td><td>{roster(row['own_board'])}</td><td>{roster(row['board'])}</td></tr>""")
    page = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>Duchess · разметка</title>
<style>body{font:15px/1.5 system-ui;color:#172840;margin:2rem auto;max-width:1180px;padding:0 12px}
th,td{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid #dfe6ee}
tr[data-result=win] strong{color:#106447}tr[data-result=loss] strong{color:#a7343c}
table{width:100%;border-collapse:collapse}th{position:sticky;top:0;background:#e8f0fc}
a{color:#175ba4}tr:hover{background:#f3f6fa}input,select{padding:.5rem;font:inherit}</style>
<h1>Поздние бои Duchess</h1><p>Координаты даны от переднего ряда каждой команды.
Знак вопроса означает неизвестный предмет. HP при вылете показывает оставшееся здоровье перед боем и ноль после него.</p>
<input id="name" placeholder="Юнит или сессия"><select id="kind"><option value="">Все исходы</option>
<option value="win">Победы</option><option value="loss">Поражения</option><option value="item">Неизвестный предмет</option></select>
<span id="count"></span><table><thead><tr><th>Сессия / матч / раунд</th><th>Исход и основание</th>
<th>Наш состав</th><th>Соперник</th></tr></thead><tbody>""" + "".join(body) + """</tbody></table>
<script>const find=document.getElementById('name'),filter=document.getElementById('kind')
function show(){
let n=0
for(const r of document.querySelectorAll('tbody tr')){
r.hidden=!(r.textContent.toLowerCase().includes(find.value.toLowerCase()) &&
(!filter.value || (filter.value==='item' ? r.dataset.item==='1':r.dataset.result===filter.value)))
if(!r.hidden)n++
}
document.getElementById('count').textContent=' Показано '+n
}
filter.onchange=find.oninput=show
show()</script></html>"""
    (out/"annotated.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last", type=int, default=7)
    parser.add_argument("--min-round", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/engine_audit/next")
    parser.add_argument("--annotated", action="store_true", help="Show the reviewed late fights")
    args = parser.parse_args()
    if args.annotated:
        labels = json.loads((ROOT / "assets/duchess_late_88.json").read_text(encoding="utf-8"))
        write_annotations(labels, args.out)
        print(args.out/"annotated.html")
        return
    if args.last < 1 or args.min_round < 1:
        parser.error("--last and --min-round must be positive")
    labels, _, _ = load_merged_labels(DEFAULT_LABEL_PATHS)
    used = {sid.split("/")[0] for sid in labels}
    sessions = sorted(p.parent for p in LOGS.glob("session_*/telemetry.jsonl")
                      if not is_sealed_holdout(p.parent.name) and p.parent.name not in used)[-args.last:]
    rows = sorted((r for s in sessions for r in session_queue(s, args.min_round)), key=priority)
    write_review(rows, sessions, args.out)
    print(json.dumps(dict(sessions=[s.name for s in sessions], count=len(rows),
                          compared_rounds=sum(bool(r["compared"]) for r in rows),
                          changed_rounds=sum(bool(r["star_changes"]) for r in rows),
                          terminal=sum(r["terminal"] for r in rows),
                          third_place_eliminations=sum(r["terminal"] and r["place"] == 3 for r in rows),
                          by_round=Counter(r["round"] for r in rows)), indent=2))


if __name__ == "__main__":
    main()
