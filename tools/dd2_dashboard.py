"""Build a self-contained offline report. No Web server or network requests."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "runs/dd2"


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8-sig"))


def bundle():
    primary = load("replay")
    reports = [load(p.relative_to(ROOT).with_suffix("").as_posix())
               for p in (ROOT/"shadow").glob("*/replay.json")]
    reports = [primary] + [r for r in reports if r.get("signature") == primary.get("signature")]
    decisions = []
    for line in (ROOT/"decisions.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["report"] and row["report"].get("alternatives"):
            decisions.append(row)
    if len(decisions) != primary["searches"]:
        raise RuntimeError("Wait for the replay to finish")
    holdout = load("holdout")
    audit = load("../dd11_audit")
    recording = next(r for r in audit["sessions"] if r["session"]==primary["session"])
    test = load("tests")
    vision = load("vision/certification")
    fights = load("combat")
    model = load("vision/model")
    train = load("training")
    repeated = load("bundle_check/runs/dd2/training") if (ROOT/"bundle_check/runs/dd2/training.json").exists() else {}
    timing = load("timing_experiment").get("targeted_losses") if (ROOT/"timing_experiment.json").exists() else None
    elapsed = sum(x["report"]["elapsed_ms"] for x in decisions)
    return dict(gates=load("gates"), version=holdout["rev"][:10], rules=holdout["rules"],
                tests=test, old=load("trial1/screen")["stats"], screen=load("screen")["stats"],
                holdout=holdout["stats"], pairs=holdout["rows"], replay=primary,
                decisions=decisions, status=recording["statuses"], fights=fights["summary"],
                real=load("combats/report")["reasons"], native=load("native"), model=model["manual"],
                training=train, vision=vision,
                reproduced=train["epochs"]==repeated.get("epochs"), timing=timing, sessions=reports,
                shadows=sum(r["searches"] for r in reports), critical=sum(r["critical"] for r in reports),
                rate=1000*sum(x["report"]["combats"] for x in decisions)/max(.001,elapsed),
                depth=mean(x["report"]["depth"] for x in decisions) if decisions else 0)


PAGE = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dagger Duchess · Лаборатория</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0c1323;color:#f2f5ff;font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1120px,95vw);margin:38px auto 60px}section,.card{background:#151f34;border:1px solid #293755;border-radius:16px;padding:22px;margin-top:18px}
h1,h2,h3,p{margin:0 0 10px}h1{font-size:clamp(28px,5vw,46px);letter-spacing:-.04em}h2{font-size:20px}
h3,.tag{font-size:12px;letter-spacing:.1em;text-transform:uppercase;font-weight:650;color:#94adff}
.muted,small,p{color:#b4c3dd}strong,b{color:white}a{color:#98b3ff} .ok{color:#79e3bc}.bad{color:#ffbc83}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr));gap:14px}
.num{font-size:30px;font-weight:700;letter-spacing:-.02em} .flex{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:10px;border-bottom:1px solid #293755}
th{font-size:12px;color:#b4c3dd}th:first-child,td:first-child{text-align:left;padding-left:0}tr:last-child td{border-bottom:0}
select{max-width:100%;background:#0d1629;color:white;font:inherit;border:1px solid #485b7e;padding:7px 12px;border-radius:8px}label{cursor:pointer}
#checks{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}#checks span{border:1px solid #3c4b65;border-radius:6px;padding:5px 10px;font-size:13px}
hr{border:none;border-top:1px solid #32415c;margin:15px 0}.note{margin-top:12px}.bar{height:5px;background:#2c3953;margin:10px 0;border-radius:3px}
.bar i{display:block;height:100%;border-radius:3px;background:#86a8ff}#note{margin:12px 0}details{margin-top:14px}summary{cursor:pointer;color:#a6bafa}
</style><main><div class="tag" id="tag"></div><div class="flex"><h1>Dagger Duchess</h1><h2 id="gate"></h2></div>
<p>Сравнение версий на одинаковых стартовых условиях. Сценарии симулятора и реальные записи оцениваются отдельно.</p>
<div id="metrics" class="grid"></div><section>
<h2>Допуск к игре</h2><p id="bounds"></p><div id="checks"></div></section>
<section><h2>Результаты симулятора</h2><div class="scroll" id="versions"></div>
<small>Обе короткие серии используют одни и те же 200 сценариев. Основная выборка содержит 1 200 других пар.</small>
<details><summary>Распределение по аренам и соперникам</summary>
<div class="flex note"><select aria-label="Группировка" id="group"><option value="arena">По аренам</option><option value="rulers">По правителям</option></select>
<small>Партия попадает в группу каждого встреченного правителя один раз.</small></div><div id="groups" class="scroll"></div></details></section>
<section><div class="flex"><h2>Выбор хода по записи</h2><label><input id="only" type="checkbox"> Только изменения</label>
<select id="pick" aria-label="Кадр"></select></div><p id="note"></p>
<div class="scroll" id="actions"></div><p class="note" id="reason"></p><div id="dive" class="scroll"></div>
<small>Экспериментальная оценка итоговых мест. Лучшие линии упорядочены с допуском потери топ-2 до 2 п.п. Защита слияний и проверки доступности могут сохранить исходный ход. Команды по записи не исполняются.</small></section>
<div class="grid" id="diag"></div>
<section><h2>Все повторы Dagger Duchess</h2><div class="scroll" id="sessions"></div>
<p class="note" id="record"></p></section>
<section><h2>Проверка механик</h2><p id="timing"></p><div id="rejected"></div>
<p class="note"><a href="mechanics.json">Правила и расхождения</a> · <a href="timing_experiment.json">Проверка таймеров</a> · <a href="baseline_check.json">Исходная версия</a></p></section>
<p class="note"><a href="holdout.json">Парные результаты</a> · <a href="replay.json">Повтор</a> · <a href="decisions.jsonl">Все ходы</a> · <a href="vision/certification.json">Разметка и ошибки</a> · <a href="combat.json">Бои</a> · <a href="knowledge.json">Механики</a> · <a href="tests.log">Тесты</a></p>
</main><script type="application/json" id="data">__DATA__</script>
<script>
const d=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
const fmt=(x,n=1)=>Number(x).toFixed(n).replace('.',','), pct=(x,n=1)=>fmt(100*x,n)+'%', pp=x=>(x>0?'+':'')+fmt(100*x,2)+' п.п.';
const html=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function table(head,rows){return '<table><thead><tr>'+head.map(s=>'<th>'+html(s)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(s=>'<td>'+html(s)+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function card(label,value,detail,frac){return '<div class="card"><h3>'+html(label)+'</h3><div class="num">'+html(value)+'</div>'+(frac==null?'':'<div class="bar"><i style="width:'+Math.min(100,frac*100)+'%"></i></div>')+'<small>'+html(detail)+'</small></div>'}
const h=d.holdout,r=d.replay,v=d.vision,f=d.fights,t=d.training,n=d.native;
const candidate=h.candidate, total=candidate.reduce((a,b)=>a+b);
$('tag').textContent='Engine 2.0   /   '+d.rules+'   /   '+d.version;
const passed=Object.values(d.gates).every(Boolean);
$('gate').className=passed?'ok':'bad';$('gate').textContent=passed?'Проверки пройдены':'Внедрение заблокировано';
$('metrics').innerHTML=card('Первое место',pct(candidate[0]/total,2),pp(h.top1.delta)+' к основной версии',candidate[0]/total)
+card('Топ-2',pct((candidate[0]+candidate[1])/total,2),pp(h.top2.delta)+' к основной версии',(candidate[0]+candidate[1])/total)
+card('Четвёртое место',pct(candidate[3]/total,2),candidate[3]+' вместо '+h.baseline[3]+' случаев',candidate[3]/total)
+card('Разведка',r.complete_after+' / '+r.peeks,'Прежде '+r.complete_before+'. Проверена полнота чтения без сверки с истиной.',r.complete_after/r.peeks);
$('bounds').textContent='Нижняя односторонняя граница 95% для прироста побед '+pp(h.top1.lower95)+' при пороге > 0. Для топ-2 '+pp(h.top2.lower95)+' при пороге > −2 п.п.';
const names={regression:'Тесты · '+d.tests.count,replay:'Повтор · '+r.frames,shadow:'Расчёты · '+d.shadows+'/500',latency:'Время',vision:'Зрение',combat:'Бои · '+f.n+'/100',screen:'Отбор',holdout:'Главная серия'};
$('checks').innerHTML=Object.entries(d.gates).map(([k,b])=>'<span class="'+(b?'ok':'bad')+'">'+(b?'✓ ':'× ')+html(names[k])+'</span>').join('');
function places(title,p){let n=p.reduce((a,b)=>a+b);return [title,n,...p.map(x=>pct(x/n,2)),pct((p[0]+p[1])/n,2)]}
$('versions').innerHTML=table(['Версия','Партий','1','2','3','4','Топ-2'],[places('Отбор · основная',d.screen.baseline),places('Отбор · первая попытка',d.old.candidate),places('Отбор · кандидат',d.screen.candidate),places('Основная',h.baseline),places('Кандидат',candidate)]);
function groups(){let g=new Map();for(let x of d.pairs){let keys=$('group').value==='arena'?[x.arena]:new Set(x.rulers.filter((_,i)=>i!==x.seat));for(let k of keys){if(!g.has(k))g.set(k,[]);g.get(k).push(x)}}
$('groups').innerHTML=table(['Группа','Матчи','Топ-1 осн.','Топ-1 канд.','Топ-2 осн.','Топ-2 канд.','4-е канд.'],[...g].sort().map(([k,rs])=>{let share=(arm,p)=>pct(rs.filter(x=>x[arm]<=p).length/rs.length);return [String(k).replaceAll('_',' '),rs.length,share('baseline',1),share('candidate',1),share('baseline',2),share('candidate',2),pct(rs.filter(x=>x.candidate===4).length/rs.length)]}))}
$('group').onchange=groups;groups();
const kind={buy_shop:'Купить',wait:'Ждать',move_on_board:'Переставить',bench_to_board:'Выставить',sell_bench:'Продать',equip_item:'Надеть предмет',unequip_item:'Снять предмет'};
function act(a){let hex=h=>'('+h.row+', '+h.col+')';return [kind[a.kind]||a.kind,a.shop_slot!=null?'из магазина №'+(a.shop_slot+1):'',a.bench_slot!=null?'резерв №'+(a.bench_slot+1):'',a.source_hex?hex(a.source_hex):'',a.target_hex?'→ '+hex(a.target_hex):''].filter(Boolean).join(' ')}
function show(){$('dive').innerHTML='';let x=d.decisions.find(x=>x.frame===Number($('pick').value));if(!x){$('note').textContent='Нет решений по этому фильтру';$('actions').innerHTML='';$('reason').textContent='';return}
let z=x.report;$('note').textContent='Соперник '+z.slot+' · Глубина '+z.depth+' · '+z.combats+' боёв · '+fmt(z.elapsed_ms)+' из '+z.budget_ms+' мс';
$('actions').innerHTML=table(['Линия','Топ-1','Топ-2','3-е','4-е','Баланс HP','Эликсир'],z.alternatives.map(a=>[a.steps.map(act).join(' → '),pct(a.p[0]),pct(a.top2),pct(a.p[2]),pct(a.p[3]),fmt(a.hp),fmt(a.cash)]));
let first=z.alternatives[0],margin=first.p[0]-z.incumbent.p[0];
$('reason').textContent='Исходный ход «'+act(x.baseline)+'». '+(z.override?'Кандидат предложил «'+act(x.candidate)+'».':'Кандидат сохранил ход.')+' Лучшая оценка относительно исходного хода по топ-1 '+pp(margin)+', по топ-2 '+pp(first.top2-z.incumbent.top2)+'.';
if(z.threat.length)$('dive').innerHTML=table(['Колонка прыжка','Клетка на общем поле','Первая цель','Урон до защиты'],z.threat.map(a=>[a.column,a.landing_global,a.target,fmt(a.raw_hit)]))}
function picks(){$('pick').innerHTML=d.decisions.filter(x=>!$('only').checked||x.report.override).map(x=>'<option value="'+Number(x.frame)+'">Кадр '+Number(x.frame)+' · Раунд '+Number(x.round)+(x.report.override?' *':'')+'</option>').join('');show()}
$('only').onchange=picks;$('pick').onchange=show;$('only').checked=d.decisions.some(x=>x.report.override);picks();
$('diag').innerHTML=card('Проверка зрения',pct(v.precision,2),'Точность среди ответов. Верно распознано '+v.correct+' из '+v.n+' видимых. Звёзды '+pct(v.stars)+'. Целиком верны '+v.complete+' из '+v.boards+' кадров. '+(v.independent?'Новые сессии.':'Независимость старых шаблонов не подтверждена.'))
+card('Скорость чтения',fmt(r.mean_read_ms,2)+' мс','95-й процентиль '+fmt(r.p95_read_ms,2)+' мс. Поисков с превышением бюджета '+r.late+'.')
+card('Прогноз боя',pct(f.accuracy),'Brier '+fmt(f.brier,3)+' против '+fmt(f.constant,3)+' по частоте. Ошибка HP '+fmt(f.hp_mae,2)+'. Только '+f.n+' проверенных боёв.')
+card('Поиск',Math.round(d.rate)+' боёв/с','Глубина '+fmt(d.depth,1)+'. На последней записи '+r.searches+' расчётов из '+r.shadow+' решений. Изменений '+r.changed+', критических ошибок '+d.critical+'.')
+card('Rust',fmt(n.speedup)+'×','Только прогноз итоговых мест. '+n.cases+' сценариев. Совпадение с Python '+(n.exact?'полное.':'неполное.'))
+card('Самообучение',t.games+' игр','Локально '+fmt(t.games_per_second,2)+' игры/с. RunPod $'+fmt(t.spend_usd,2)+'. Точность NNUE на '+t.epochs.at(-1).nnue.val_samples+' примерах '+pct(t.epochs.at(-1).nnue.val_acc)+'. '+(d.reproduced?'Получены те же результаты из архива.':''));
$('sessions').innerHTML=table(['Сессия','Кадры','Разведка до','После','Решения','Расчёты','Изменения','Ошибки'],d.sessions.map(s=>[s.session.slice(8),s.frames,s.complete_before+'/'+s.peeks,s.complete_after+'/'+s.peeks,s.shadow,s.searches,s.changed,s.critical]));
$('timing').textContent=d.timing?'Отдельно проверены два проигрыша с Mini P.E.K.K.A и Royal Ghost. Результат прогноза одинаков до и после исправления таймеров. Эти отобранные вручную случаи исключены из общей метрики.':'';
const st=d.status;
$('record').textContent='В исходной сессии подтверждено '+st.confirmed+' действий. Исход неизвестен у '+st.unknown+', прервано '+st.interrupted+', без изменения состояния '+st.unchanged+'. Вмешательства пользователя исключают оценку самостоятельной игры по этим матчам.';
const causes={unverified_opponent:'Соперник не подтверждён',no_enemy_board:'Нет состава',wrong_opponent:'Другой соперник',scout_only:'Есть только разведка',unknown_unit:'Неизвестный боец',invalid_hp:'Неясно здоровье'};
$('rejected').innerHTML=table(['Причина исключения из проверки боёв','Раунды'],Object.entries(d.real).map(([k,v])=>[causes[k]||k,v]));
</script></html>"""


if __name__ == "__main__":
    data = json.dumps(bundle(),ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    (ROOT/"dashboard.html").write_text(PAGE.replace("__DATA__",data),encoding="utf-8")
    print(ROOT/"dashboard.html")
