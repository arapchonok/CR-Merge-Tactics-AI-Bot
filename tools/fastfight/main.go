// Fights of mt_combat.py at machine speed.
//
// A line-by-line port of Combat.run with Python's own random numbers, so that the same seed gives the
// same fight. Numbers (health, damage, map, parameters) come from Python in the first line; only the
// rules live here. tests/test_fast_fight.py compares the two engines.
//
//	go build -C tools/fastfight -o ../../assets/fastfight.exe .
//
// Protocol: one JSON object per line on stdin, one answer per line on stdout.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

// ---------------------------------------------------------------- Python's random.Random

type mt struct {
	s       [624]uint32
	i       int
	next    float64
	hasNext bool
}

func (m *mt) genrand(seed uint32) {
	m.s[0] = seed
	for j := 1; j < 624; j++ {
		m.s[j] = 1812433253*(m.s[j-1]^(m.s[j-1]>>30)) + uint32(j)
	}
	m.i = 624
}

var base mt // init_genrand(19650218), the same for every seed

func (m *mt) seed(v int64) {
	if v < 0 {
		v = -v
	}
	key := [2]uint32{uint32(v), uint32(v >> 32)}
	n := 1
	if key[1] != 0 {
		n = 2
	}
	m.s, m.i, m.hasNext = base.s, 624, false
	i, j := 1, 0
	for k := 624; k > 0; k-- {
		m.s[i] = (m.s[i] ^ ((m.s[i-1] ^ (m.s[i-1] >> 30)) * 1664525)) + key[j] + uint32(j)
		i++
		j++
		if i >= 624 {
			m.s[0] = m.s[623]
			i = 1
		}
		if j >= n {
			j = 0
		}
	}
	for k := 623; k > 0; k-- {
		m.s[i] = (m.s[i] ^ ((m.s[i-1] ^ (m.s[i-1] >> 30)) * 1566083941)) - uint32(i)
		i++
		if i >= 624 {
			m.s[0] = m.s[623]
			i = 1
		}
	}
	m.s[0] = 0x80000000
}

func (m *mt) u32() uint32 {
	if m.i >= 624 {
		s := &m.s
		for k := 0; k < 624; k++ {
			y := s[k]&0x80000000 | s[(k+1)%624]&0x7fffffff
			v := s[(k+397)%624] ^ y>>1
			if y&1 != 0 {
				v ^= 0x9908b0df
			}
			s[k] = v
		}
		m.i = 0
	}
	y := m.s[m.i]
	m.i++
	y ^= y >> 11
	y ^= y << 7 & 0x9d2c5680
	y ^= y << 15 & 0xefc60000
	return y ^ y>>18
}

func (m *mt) random() float64 {
	a, b := m.u32()>>5, m.u32()>>6
	return (float64(a)*67108864.0 + float64(b)) * (1.0 / 9007199254740992.0)
}

func (m *mt) below(n int) int {
	k := bits.Len(uint(n))
	for {
		if r := int(m.u32() >> (32 - k)); r < n {
			return r
		}
	}
}

func (m *mt) gauss(sigma float64) float64 {
	if m.hasNext {
		m.hasNext = false
		return m.next * sigma
	}
	x := m.random() * (2 * math.Pi)
	g := math.Sqrt(-2.0 * math.Log(1.0-m.random()))
	m.next, m.hasNext = math.Sin(x)*g, true
	return math.Cos(x) * g * sigma
}

// ---------------------------------------------------------------- tables sent by Python

type troop struct {
	Hp, Dmg, Interval   [4]float64
	Reach, Move         float64
	HpM, DmgM, HsM, MsM float64
	Traits              []string
	Cost                int
	Troop, Mobile, Pool bool
	Fixed               *[4]float64
	AbilityTime         float64 // seconds, ability_time already applied
	Timed, Lasting      bool    // TIMED and LASTING of mt_combat.py
	Hit                 *[4]int
	Proxy               []string
	ProxyW              []float64
	name                string
	traits              uint32
	proxy               []uint32
	kind                int
}

type tables struct {
	Units     map[string]*troop
	Dist      [40][40]int
	Neighbors [40][]int
	X, Y      [40]float64
	Jump      [2][5][]int
	Pow14     []float64
	Tps       float64
	P         struct {
		First       float64 `json:"first_attack_delay"`
		Timer       float64 `json:"fixed_timer_mult"`
		HitScale    float64 `json:"hit_threshold_scale"`
		Shield      float64 `json:"shield_mult"`
		CritChance  float64 `json:"crit_chance"`
		CritMult    float64 `json:"crit_mult"`
		Ability     float64 `json:"ability_damage_mult"`
		StartJitter float64 `json:"start_jitter"`
		TempoJitter float64 `json:"tempo_jitter"`
		Retarget    float64 `json:"retarget_delay"`
		ShotBase    float64 `json:"projectile_base"`
		ShotPerHex  float64 `json:"projectile_per_hex"`
		Windup      float64 `json:"windup"`
		AbilityTime float64 `json:"ability_time"`
	}
}

var tb tables
var line [2][40][40][40]bool // aligned(src, target, p, cone)

const (
	ace = iota
	noble
	forest
	undead
	tank
	superstar
	warrior
	clan
	ranger
	assassin
	blaster
	goblin
	nTraits
)

var traitNames = map[string]int{"ace": ace, "noble": noble, "forest": forest, "undead": undead, "tank": tank,
	"superstar": superstar, "warrior": warrior, "clan": clan, "ranger": ranger, "assassin": assassin,
	"blaster": blaster, "goblin": goblin}

const (
	dagger = 1 << iota
	maidensShield
	legendaryShield
	pekkasSword
	princesLance
	valkyriesAxe
	jar
	blessing
	queensCape
	hook
	legendaryLance
	legendaryAxe
	unknownItem
)

var itemNames = map[string]uint32{"dagger": dagger, "maidens_shield": maidensShield,
	"legendary_shield": legendaryShield, "pekkas_sword": pekkasSword, "princes_lance": princesLance,
	"valkyries_axe": valkyriesAxe, "lumberjacks_jar": jar, "battle_healers_blessing": blessing,
	"archer_queens_cape": queensCape, "fishermans_hook": hook, "legendary_lance": legendaryLance,
	"legendary_axe": legendaryAxe, "unknown_item": unknownItem}

const (
	other = iota
	knight
	witch
	royalGhost
	miniPekka
	tombstone
	theEcho
	elixirCollector
	giant
	megaKnight
	royalGiant
	pekka
	barbarian
	archer
	stabGoblin
	valkyrie
	dartGoblin
	bomber
	princess
	bandit
	goblinMachine
	magicArcher
	archerQueen
	bossBandit
	tesla
	xBow
	mortar
	infernoTower
	musketeer
	darkPrince
	giantSkeleton
	goldenKnight
	goblinDemolisher
	executioner
	skeletonKing
	firecracker
)

var kinds = map[string]int{"knight": knight, "witch": witch, "royal_ghost": royalGhost, "mini_pekka": miniPekka,
	"tombstone": tombstone, "the_echo": theEcho, "elixir_collector": elixirCollector, "giant": giant,
	"mega_knight": megaKnight, "royal_giant": royalGiant, "pekka": pekka, "barbarian": barbarian, "archer": archer,
	"stab_goblin": stabGoblin, "valkyrie": valkyrie, "dart_goblin": dartGoblin, "bomber": bomber,
	"princess": princess, "bandit": bandit, "goblin_machine": goblinMachine, "magic_archer": magicArcher,
	"archer_queen": archerQueen, "boss_bandit": bossBandit, "tesla": tesla, "x_bow": xBow, "mortar": mortar,
	"inferno_tower": infernoTower, "musketeer": musketeer, "dark_prince": darkPrince,
	"giant_skeleton": giantSkeleton, "golden_knight": goldenKnight, "goblin_demolisher": goblinDemolisher,
	"executioner": executioner, "skeleton_king": skeletonKing, "firecracker": firecracker}

const (
	noTile = iota
	tileJump
	tileCursed
	tileInvisible
)

const curseShare, curseTick = .03, .25 // CURSE_SHARE and CURSE_TICK of mt_combat.py

var tileNames = map[string]int{"": noTile, "jump": tileJump, "cursed": tileCursed, "invisibility": tileInvisible}

func aligned(src, target, p, cone int) bool { return line[cone][src][target][p] }

func prepare() error {
	for name, t := range tb.Units {
		t.name, t.kind = name, kinds[name]
		for _, tr := range t.Traits {
			if k, ok := traitNames[tr]; ok {
				t.traits |= 1 << k
			}
		}
		for _, it := range t.Proxy {
			t.proxy = append(t.proxy, itemNames[it])
		}
	}
	for _, need := range []string{"queen", "skeleton"} {
		if tb.Units[need] == nil {
			return fmt.Errorf("no table for %s", need)
		}
	}
	for s := 0; s < 40; s++ {
		for t := 0; t < 40; t++ {
			x, y := tb.X[t]-tb.X[s], tb.Y[t]-tb.Y[s]
			for p := 0; p < 40; p++ {
				dx, dy := tb.X[p]-tb.X[s], tb.Y[p]-tb.Y[s]
				dot := x*dx + y*dy
				off := math.Abs(dx*y - dy*x)
				line[0][s][t][p] = dot > 0 && off <= .49*math.Hypot(x, y)
				line[1][s][t][p] = dot > 0 && off <= dot*.68
			}
		}
	}
	base.genrand(19650218)
	return nil
}

// ---------------------------------------------------------------- one fight

type unitIn struct {
	T     string   `json:"t"`
	I     int      `json:"i"`
	P     int      `json:"p"`
	Scale float64  `json:"s"`
	Items []string `json:"g"`
	Tile  string   `json:"l"`
}

type spawn struct {
	t      *troop
	i, p   int
	scale  float64
	items  uint32
	traits uint32
	tile   int
}

type sideIn struct {
	Ruler  string  `json:"ruler"`
	Losses float64 `json:"losses"`
	Undead float64 `json:"undead"`
	Shield string  `json:"shield"`
	Ronin  int     `json:"ronin"`
}

type unit struct {
	t                                           *troop
	kind, team, i, p                            int
	scale, dmgMult, tempo                       float64
	items, traits                               uint32
	tile                                        int
	hp, maximum, power, interval, reach, move   float64
	bonus, haste, moveBonus, drain, shield      float64
	blocks, hits, attacks, uses, streak, poison int
	goblinPaid, rush, spinning, triggered       bool
	warden, lava                                bool
	target, taunter, king, aim                  *unit
	taunt, hidden, stun, slow, rage, clan, mark float64
	slowFactor, rageFactor                      float64
	tiers                                       [nTraits]int
	kills                                       []float64
	wound                                       bool    // the wind-up before the next hit is done
	hold                                        float64 // seconds a timed ability adds before the next action
}

const (
	byCount = iota // every N-th hit is the ability
	normalHit
	abilityHit
)

const (
	evAct = iota
	evCast
	evCurse
	evForest
	evWarden
	evRonin
	evSnipe
	evCharge
	evBomb
	evPoison
	evReturn
	evShot
	evSpin
	evLava
	evVolley
	evRocket
)

type event struct {
	t     float64
	n     int
	kind  int
	u, v  *unit
	side  int
	extra float64
}

type combat struct {
	rng       mt
	ctx       *[2]sideIn
	lastStand bool
	t         float64
	sides     [2][]*unit
	elixir    [2]int
	progress  [2]int
	gain      [2]float64
	defeated  [2]int
	first     [2]string
	queue     []event
	serial    int
	bombs     int
	pool      []unit
	used      int
	buf       []*unit
}

func pymin(a, b float64) float64 { // min(a, b) keeps a on a tie, like Python
	if b < a {
		return b
	}
	return a
}

func pymax(a, b float64) float64 {
	if b > a {
		return b
	}
	return a
}

func tier3(n int, a, b, c float64) float64 {
	switch n {
	case 1:
		return a
	case 2:
		return b
	case 3:
		return c
	}
	return 0
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

func (u *unit) levelStats() {
	t, i := u.t, u.i
	u.maximum, u.power, u.interval, u.reach, u.move = t.Hp[i], t.Dmg[i], t.Interval[i], t.Reach, t.Move
	if u.items&dagger != 0 {
		u.reach++
	}
	u.dmgMult = t.DmgM
	u.maximum *= t.HpM
	u.power *= t.DmgM
	u.interval /= t.HsM
	u.move /= t.MsM
	u.maximum *= u.scale
	u.power *= u.scale
	u.dmgMult *= u.scale
}

func (u *unit) upgrade() {
	if u.i < 3 {
		before := u.maximum
		u.i++
		u.levelStats()
		u.hp += u.maximum - before
	}
}

func (u *unit) effect(tr int, a, b, c float64) float64 { return tier3(u.tiers[tr], a, b, c) }

func (u *unit) speed(t float64, moving bool) float64 {
	s := 1 + u.haste
	if moving {
		s = 1 + u.moveBonus
	}
	if t >= 5 {
		s += u.effect(warrior, .3, .6, 1.2)
	}
	if t < u.rage {
		s += u.rageFactor
	}
	if !moving {
		if u.items&dagger != 0 && u.uses < 8 {
			s += 1.8
		}
		if t < u.clan {
			s += u.effect(clan, .15, .30, .60)
		}
		s += u.effect(ranger, .05, .08, .12) * float64(min(10, u.attacks))
		if u.tiers[assassin] != 0 {
			n := 0
			for _, end := range u.kills {
				if end > t {
					n++
				}
			}
			s += u.effect(assassin, .5, 1, 2) * float64(n)
		}
	}
	if t < u.slow {
		s -= u.slowFactor
	}
	return pymax(.15, s)
}

func (c *combat) newUnit(team int, s spawn) *unit {
	if c.used == len(c.pool) {
		c.pool, c.used = make([]unit, 64), 0 // units already handed out keep the old block
	}
	u := &c.pool[c.used]
	c.used++
	kills := u.kills[:0]
	*u = unit{t: s.t, kind: s.t.kind, team: team, i: s.i, p: s.p, scale: s.scale, tempo: 1, items: s.items,
		traits: s.traits, tile: s.tile, kills: kills}
	u.levelStats()
	u.hp = u.maximum
	if s.items&(maidensShield|legendaryShield) != 0 {
		u.blocks = 5
	}
	return u
}

func round6(x float64) float64 {
	y := x * 1e6
	n := math.Floor(y)
	if f := y - n; f < .499 {
		return n / 1e6
	} else if f > .501 {
		return (n + 1) / 1e6
	}
	r, _ := strconv.ParseFloat(strconv.FormatFloat(x, 'f', 6, 64), 64)
	return r
}

func (e *event) before(o *event) bool { return e.t < o.t || e.t == o.t && e.n < o.n }

func (c *combat) push(e event) {
	e.n = c.serial
	c.serial++
	q := append(c.queue, e)
	i := len(q) - 1
	for i > 0 {
		up := (i - 1) / 2
		if !e.before(&q[up]) {
			break
		}
		q[i] = q[up]
		i = up
	}
	q[i] = e
	c.queue = q
}

func (c *combat) pop() event {
	q := c.queue
	top, last := q[0], q[len(q)-1]
	q = q[:len(q)-1]
	if n := len(q); n > 0 {
		i := 0
		for {
			k := 2*i + 1
			if k >= n {
				break
			}
			if k+1 < n && q[k+1].before(&q[k]) {
				k++
			}
			if !q[k].before(&last) {
				break
			}
			q[i] = q[k]
			i = k
		}
		q[i] = last
	}
	c.queue = q
	return top
}

func (c *combat) schedule(dt float64, kind int, u, v *unit, side int, extra float64) {
	c.push(event{t: round6(c.t + dt), kind: kind, u: u, v: v, side: side, extra: extra})
}

func (c *combat) busy() (m uint64) {
	for s := range c.sides {
		for _, v := range c.sides[s] {
			m |= 1 << v.p
		}
	}
	return
}

func (c *combat) free(center int, far bool) int {
	busy, best, at := c.busy(), 1<<30, -1
	d := &tb.Dist[center]
	if far {
		for p := 0; p < 40; p++ {
			if busy>>p&1 == 0 && d[p] < best {
				best, at = d[p], p
			}
		}
		return at
	}
	for _, p := range tb.Neighbors[center] {
		if busy>>p&1 == 0 && d[p] < best {
			best, at = d[p], p
		}
	}
	return at
}

func (c *combat) list(from int) []*unit { return c.buf[from:len(c.buf):len(c.buf)] }

func (c *combat) enemies(u *unit) []*unit {
	from := len(c.buf)
	for _, v := range c.sides[1-u.team] {
		if c.t >= v.hidden && (v.kind != tesla || tb.Dist[u.p][v.p] <= 2 || v.attacks != 0) {
			c.buf = append(c.buf, v)
		}
	}
	return c.list(from)
}

func (c *combat) area(side, p, radius int) []*unit {
	from := len(c.buf)
	for _, v := range c.sides[side] {
		if tb.Dist[p][v.p] <= radius {
			c.buf = append(c.buf, v)
		}
	}
	return c.list(from)
}

func (c *combat) displace(u, v *unit, steps int) {
	if !v.t.Mobile || v.blocks != 0 || v.shield > 0 && v.tiers[tank] != 0 {
		return
	}
	c.shift(u, v, steps)
}

// shift moves v away from u. A shield does not stop a unit's own jump.
func (c *combat) shift(u, v *unit, steps int) {
	sign := 1
	if steps < 0 {
		sign, steps = -1, -steps
	}
	d := &tb.Dist[u.p]
	for ; steps > 0; steps-- {
		busy := c.busy()
		d = &tb.Dist[u.p]
		at, best := v.p, sign*d[v.p]
		for _, p := range tb.Neighbors[v.p] {
			if busy>>p&1 == 0 && sign*d[p] > best {
				at, best = p, sign*d[p]
			}
		}
		v.p = at
	}
}

func (c *combat) summon(u *unit, n int, name string) {
	for ; n > 0; n-- {
		pos := c.free(u.p, true)
		if pos < 0 {
			break
		}
		t := tb.Units[name]
		v := c.newUnit(u.team, spawn{t: t, i: u.i, p: pos, scale: 1, traits: t.traits})
		v.tiers[undead] = u.tiers[undead]
		v.drain = u.effect(ace, .08, .15, .3)
		v.bonus = v.drain
		c.sides[u.team] = append(c.sides[u.team], v)
		c.schedule(.3, evAct, v, nil, 0, 0)
		if u.kind == tombstone && name == "skeleton" {
			c.progress[u.team]++
		}
	}
}

func (c *combat) kill(u, v *unit) {
	s, found := v.team, false
	for k, w := range c.sides[s] {
		if w == v {
			c.sides[s] = append(c.sides[s][:k], c.sides[s][k+1:]...)
			found = true
			break
		}
	}
	if !found {
		panic("killed twice: " + v.t.name)
	}
	if s != u.team {
		u.kills = append(u.kills, c.t+3)
		if v.t.Troop {
			c.defeated[u.team]++
			if c.first[u.team] == "" {
				c.first[u.team] = v.t.name
			}
		}
		if u.kind == theEcho || u.t.Pool && c.ctx[u.team].Ruler == "battle_machine" {
			c.progress[u.team]++
		}
		gain := 0.
		for _, ally := range c.sides[u.team] {
			if buff := ally.effect(undead, .01, .02, .04); buff != 0 {
				hp := ally.maximum * buff
				ally.hp += hp
				ally.maximum += hp
				ally.bonus += buff
				gain = buff
			}
		}
		c.gain[u.team] += gain
	}
	if v.kind == giantSkeleton {
		c.bombs++
		c.schedule(1.5, evBomb, v, nil, 0, 0)
	}
	if v.kind == tombstone {
		c.summon(v, 1, "queen")
		for _, w := range c.area(1-s, v.p, 1+b2i(v.i == 3)) {
			w.stun = pymax(w.stun, c.t+1)
		}
	}
	if v.king != nil && v.king.hp > 0 && v.mark >= c.t {
		c.summon(v.king, 1, "skeleton")
	}
	if v.tile == tileCursed {
		for _, w := range c.area(1-s, v.p, 2) {
			c.hit(v, w, v.maximum*.35, 0, true, 0, 0)
		}
	}
	if v.items&(jar|blessing) != 0 {
		for _, w := range c.area(s, v.p, 2) {
			if v.items&jar != 0 {
				w.rage, w.rageFactor = c.t+5, .30
			}
			if v.items&blessing != 0 {
				w.hp = pymin(w.maximum, w.hp+500)
			}
		}
	}
	if s != u.team && u.hp > 0 && u.kind == goldenKnight {
		if targets := c.enemies(u); len(targets) > 0 {
			w := weakest(targets)
			if p := c.free(w.p, false); p >= 0 {
				u.p = p
			}
			c.hit(u, w, c.ability(u, u.power*[4]float64{2, 2.5, 3, 5}[u.i], false), 0, false, 0, 0)
		}
	}
}

func weakest(l []*unit) *unit {
	v := l[0]
	for _, w := range l[1:] {
		if w.hp < v.hp {
			v = w
		}
	}
	return v
}

func nearest(l []*unit, p int) *unit {
	v := l[0]
	for _, w := range l[1:] {
		if tb.Dist[p][w.p] < tb.Dist[p][v.p] {
			v = w
		}
	}
	return v
}

func farthest(l []*unit, p int) *unit {
	v := l[0]
	for _, w := range l[1:] {
		if tb.Dist[p][w.p] > tb.Dist[p][v.p] {
			v = w
		}
	}
	return v
}

func (c *combat) ability(u *unit, amount float64, flat bool) float64 {
	if flat {
		amount *= u.dmgMult
	}
	return amount * tb.P.Ability
}

func (c *combat) breakShield(v *unit) {
	v.warden = false
	effect := c.ctx[v.team].Shield
	side := 1 - v.team
	if effect == "rage" || effect == "star" {
		side = v.team
	}
	for _, w := range c.area(side, v.p, 2) {
		c.progress[v.team]++
		switch effect {
		case "star":
			w.upgrade()
		case "rage":
			w.rage, w.rageFactor = 99, .5
		case "slow":
			w.slow, w.slowFactor = 99, .35
		case "lava":
			if !w.lava {
				w.lava = true
				c.schedule(1, evLava, w, v, 0, 0)
			}
		}
	}
}

func (c *combat) hit(u, v *unit, amount, stun float64, direct bool, push int, slow float64) bool {
	if v.hp <= 0 {
		return false
	}
	if v.blocks != 0 {
		v.blocks--
		if v.items&legendaryShield != 0 {
			c.displace(v, u, 3)
		}
		return false
	}
	if !direct {
		boost := 1 + u.bonus + float64(tb.Dist[u.p][v.p])*u.effect(blaster, .1, .15, .30)
		if c.lastStand {
			n := 0
			for _, w := range c.sides[u.team] {
				n += b2i(w.t.Troop)
			}
			if n == 1 {
				boost++
			}
		}
		chance, mult := tb.P.CritChance, tb.P.CritMult
		if u.tiers[goblin] == 3 {
			chance, mult = .5, 2
		}
		if c.rng.random() < chance {
			boost *= mult
		}
		amount *= boost * (1 - v.effect(noble, .15, .30, .60))
	}
	absorbed := pymin(v.shield, amount)
	v.shield -= absorbed
	amount -= absorbed
	if absorbed != 0 && v.shield == 0 && v.warden {
		c.breakShield(v)
	}
	if v.shield == 0 || v.tiers[tank] == 0 {
		v.stun = pymax(v.stun, c.t+stun)
		if push != 0 {
			c.displace(u, v, push)
		}
		if slow != 0 {
			v.slow, v.slowFactor = c.t+3, slow
		}
	}
	if u.hp > 0 && u != v && !direct {
		u.hp = pymin(u.maximum, u.hp+pymin(v.hp, amount)*u.drain)
	}
	v.hp -= amount
	if v.hp <= 0 {
		c.kill(u, v)
	} else if v.hp < .5*v.maximum && !v.triggered {
		v.triggered = true
		if v.tiers[clan] != 0 {
			v.hp = pymin(v.maximum, v.hp+v.maximum*v.effect(clan, .30, .50, 1))
			v.clan = c.t + 3
		}
		if v.items&queensCape != 0 {
			v.hidden, v.rage, v.rageFactor = c.t+5, c.t+5, .5
		}
		if v.kind == goblinDemolisher {
			v.rush = true
			v.moveBonus += .33
		}
	}
	return true
}

func (c *combat) cast(u *unit, targets []*unit) {
	i, side := u.i, 1-u.team
	switch u.kind {
	case elixirCollector:
		c.elixir[u.team]++
		return
	case witch:
		c.summon(u, [4]int{2, 3, 4, 8}[i], "skeleton")
		return
	case tombstone:
		c.summon(u, 1, "skeleton")
		return
	case miniPekka:
		from := len(c.buf)
		for _, a := range c.sides[u.team] {
			if a != u && a.hp > 0 && a.t.Troop && a.i < 3 {
				c.buf = append(c.buf, a)
			}
		}
		if l := c.list(from); len(l) > 0 {
			l[c.rng.below(len(l))].upgrade()
		}
		return
	case royalGhost:
		u.hidden = pymax(u.hidden, c.t+3)
		return
	case knight:
		for _, w := range c.area(side, u.p, i+1) {
			if w.blocks == 0 && !(w.tiers[tank] != 0 && w.shield != 0) {
				w.taunt, w.taunter = c.t+2, u
			}
		}
		return
	}
	if len(targets) == 0 {
		return
	}
	v := nearest(targets, u.p)
	switch u.kind {
	case theEcho:
		vp := v.p
		if i == 3 {
			for _, w := range c.area(side, vp, 1) {
				c.hit(u, w, w.hp+w.shield, 0, true, 0, 0)
			}
		} else {
			c.hit(u, v, v.hp+v.shield, 0, true, 0, 0)
		}
		p := vp
		if c.busy()>>vp&1 != 0 {
			p = c.free(vp, false)
		}
		if p >= 0 {
			u.p = p
		}
	case megaKnight:
		r := [4]int{2, 2, 3, 4}[i]
		best := -1
		for _, a := range targets {
			n := 0
			for _, w := range c.sides[side] {
				n += b2i(tb.Dist[a.p][w.p] <= r)
			}
			if n > best {
				best, v = n, a
			}
		}
		if p := c.free(v.p, false); p >= 0 {
			u.p = p
		}
		for _, w := range c.area(side, v.p, r) {
			c.hit(u, w, c.ability(u, u.power, false), 2, false, 0, 0)
		}
	case giant:
		c.hit(u, v, c.ability(u, v.maximum*[4]float64{.2, .3, .5, .8}[i], false), 2, false, 5, 0)
	case royalGiant:
		c.hit(u, v, c.ability(u, u.power*2, false), float64(1+b2i(i == 3)), false, 2, 0)
	case pekka:
		for _, w := range c.area(side, u.p, 3+b2i(i == 3)) {
			if aligned(u.p, v.p, w.p, 0) {
				c.hit(u, w, c.ability(u, u.power*1.5, false), 0, false, 0, 0)
			}
		}
	}
}

func hitThreshold(t *troop, i int) int {
	if tb.P.HitScale == 1 {
		return t.Hit[i]
	}
	return max(1, int(math.RoundToEven(float64(t.Hit[i])*tb.P.HitScale)))
}

func (c *combat) attack(u, v *unit, targets []*unit, special int) {
	kind, i, side := u.kind, u.i, 1-u.team
	u.attacks++
	u.uses++
	n, need, trigger := u.attacks, 0, special == abilityHit
	if u.t.Hit != nil {
		need = hitThreshold(u.t, i)
	}
	if special == byCount {
		u.hits++
		trigger = u.t.Hit != nil && u.hits >= need
		if kind == stabGoblin && u.goblinPaid {
			trigger = false
		}
		if trigger {
			u.hits = 0
		}
	}
	if u.items&legendaryLance != 0 && n == 1 {
		c.hit(u, v, v.hp+v.shield, 0, true, 0, 0)
		return
	}
	if u.items&hook != 0 && n == 1 {
		c.hit(u, v, 0, 0, false, -5, .5)
		return
	}
	dmg, slow, push := u.power, 0., 0
	if u.items&princesLance != 0 && n <= 3 {
		push = 2
	}
	if u.items&legendaryAxe != 0 && n <= 5 {
		for _, w := range c.area(side, v.p, 3) {
			c.displace(u, w, -3)
			if w != v {
				c.hit(u, w, dmg, 0, false, 0, 0)
			}
		}
	}
	if u.items&valkyriesAxe != 0 && n <= 3 {
		for _, w := range c.area(side, v.p, 2) {
			if w != v {
				c.hit(u, w, dmg, 0, false, 0, 0)
			}
		}
	}
	switch {
	case kind == infernoTower:
		if u.target == v {
			u.streak++
		} else {
			u.streak = 0
		}
		u.target = v
		limit := [4]float64{785, 1241, 2030, 3245}[i] * u.dmgMult
		dmg = pymin(limit, dmg*tb.Pow14[u.streak])
	case kind == tesla:
		k := i + 1
		for _, w := range targets {
			if w != v && tb.Dist[u.p][w.p] <= 2 && k > 0 {
				k--
				c.buf = append(c.buf, w)
			}
		}
		for _, w := range c.list(len(c.buf) - (i + 1 - k)) {
			c.hit(u, w, dmg, 0, false, 0, 0)
		}
	case kind == goblinDemolisher && u.rush:
		for _, w := range c.area(side, u.p, 1+b2i(i == 3)) {
			c.hit(u, w, c.ability(u, [4]float64{400, 600, 1200, 4000}[i], true), 0, false, 0, 0)
		}
		if u.hp > 0 {
			u.hp = 0
			c.kill(u, u)
		}
		return
	case kind == bomber || kind == princess:
		if kind == princess && trigger {
			dmg *= 1.5
			dmg *= tb.P.Ability
			slow = .30
			if i == 3 {
				slow = .60
			}
		}
		for _, w := range c.area(side, v.p, 2) {
			if w != v {
				c.hit(u, w, dmg*.5, 0, false, 0, slow)
			}
		}
	case kind == executioner || kind == skeletonKing || kind == firecracker:
		reach, from, cone, part := 4+i, u.p, 1, 1.
		switch kind {
		case executioner:
			cone = 0
		case skeletonKing:
			reach = 2 + b2i(i == 3)
		case firecracker:
			reach, from, part = 2+2*b2i(i == 3), v.p, .2
		}
		for _, w := range c.area(side, from, reach) {
			if kind == firecracker && tb.Dist[u.p][w.p] <= tb.Dist[u.p][v.p] {
				continue
			}
			if !aligned(u.p, v.p, w.p, cone) {
				continue
			}
			if kind == skeletonKing {
				w.king, w.mark = u, c.t+2
			}
			if w != v {
				c.hit(u, w, dmg*part, 0, false, 0, 0)
			}
			if kind == executioner {
				c.schedule(.3, evReturn, u, w, 0, 0)
			}
		}
	case kind == magicArcher && trigger:
		dmg *= 2
		dmg *= tb.P.Ability
	case kind == bossBandit && 3 <= tb.Dist[u.p][v.p] && tb.Dist[u.p][v.p] <= 4:
		dmg *= [4]float64{1.5, 2, 3, 6}[i]
		dmg *= tb.P.Ability
		if p := c.free(v.p, false); p >= 0 {
			u.p = p
		}
	}
	landed := c.hit(u, v, dmg, 0, false, push, slow)
	if u.hp <= 0 {
		return
	}
	if kind == dartGoblin && n >= need && landed && v.hp > 0 && v.poison < 5 {
		v.poison++
		for j := 1; j <= 3; j++ {
			c.schedule(float64(j), evPoison, u, v, j, 0)
		}
	}
	if !trigger {
		return
	}
	switch kind {
	case bomber, magicArcher:
		count := [4]int{2, 2, 2, 4}[i]
		if kind == magicArcher {
			count = [4]int{2, 3, 4, 6}[i]
		}
		seen := [8]*unit{v}
		for k := 1; k <= count; k++ {
			from := len(c.buf)
		next:
			for _, w := range c.sides[side] {
				if tb.Dist[v.p][w.p] > 2 {
					continue
				}
				for _, s := range seen[:k] {
					if s == w {
						continue next
					}
				}
				c.buf = append(c.buf, w)
			}
			bounce := c.list(from)
			if len(bounce) == 0 {
				break
			}
			v = bounce[c.rng.below(len(bounce))]
			seen[k] = v
			d := dmg
			if kind == bomber {
				d = c.ability(u, dmg*.90, false)
			}
			c.hit(u, v, d, 0, false, 0, 0)
		}
	case archer:
		if n == need {
			u.bonus += float64(1 + b2i(i == 3))
		}
	case barbarian:
		if n == need {
			if i == 3 {
				u.haste++
				u.moveBonus += .6
			} else {
				u.haste += .5
				u.moveBonus += .3
			}
		}
	case stabGoblin:
		u.goblinPaid = true
		c.elixir[u.team] += 1 << i
	case valkyrie:
		if !u.spinning {
			u.spinning = true
			c.schedule(.5, evSpin, u, nil, 0, 0)
		}
	case bossBandit:
		c.shift(v, u, 3)
	case archerQueen:
		u.hidden = c.t + 2
		for j := 0; j < 4; j++ {
			c.schedule(.15*float64(j), evVolley, u, nil, 0, 0)
		}
	case goblinMachine:
		for j := 0; j < [4]int{2, 3, 4, 6}[i]; j++ {
			c.schedule(.15*float64(j), evRocket, u, nil, 0, 0)
		}
	case bandit:
		if targets := c.enemies(u); len(targets) > 0 {
			far := farthest(targets, u.p)
			for _, w := range targets {
				if aligned(u.p, far.p, w.p, 0) {
					c.hit(u, w, c.ability(u, dmg, false), 1, false, 0, 0)
				}
			}
			if p := c.free(far.p, false); p >= 0 {
				u.p = p
			}
		}
	}
}

func (c *combat) act(u *unit) {
	targets := c.enemies(u)
	if u.kind == mortar {
		from := len(c.buf)
		for _, w := range targets {
			if d := tb.Dist[u.p][w.p]; 2 <= d && d <= 6 {
				c.buf = append(c.buf, w)
			}
		}
		targets = c.list(from)
	}
	if len(targets) == 0 {
		u.wound = false
		c.schedule(.25, evAct, u, nil, 0, 0)
		return
	}
	hooking := u.attacks == 0 && u.items&hook != 0
	var v *unit
	if hooking {
		for _, w := range targets {
			if d := tb.Dist[u.p][w.p]; d <= 5 && (v == nil || d > tb.Dist[u.p][v.p]) {
				v = w
			}
		}
	}
	if v == nil && u.taunt > c.t {
		for _, w := range targets {
			if w == u.taunter {
				v = w
			}
		}
	}
	if v == nil {
		switch {
		case u.kind == mortar || u.kind == princess:
			v = farthest(targets, u.p)
		case u.kind == xBow || u.rush:
			v = weakest(targets)
		default:
			v = nearest(targets, u.p)
		}
	}
	d := tb.Dist[u.p][v.p]
	reach := u.reach + float64(b2i(u.tiers[blaster] != 0))
	if hooking {
		reach = 5
	}
	if u.rush {
		reach = 1
	}
	dash := u.kind == bossBandit && 3 <= d && d <= 4
	if float64(d) > reach && !dash {
		if u.t.Mobile {
			busy, at := c.busy(), -1
			for _, p := range tb.Neighbors[u.p] {
				if x := tb.Dist[p][v.p]; busy>>p&1 == 0 && x <= d && (at < 0 || x < tb.Dist[at][v.p]) {
					at = p
				}
			}
			if at >= 0 {
				u.p = at
			}
		}
		u.wound = false
		c.schedule(pymax(.08, u.move/u.speed(c.t, true)), evAct, u, nil, 0, 0)
	} else if !u.spinning {
		delay := u.interval * u.tempo / u.speed(c.t, false)
		if tb.P.Windup > 0 && !u.wound {
			u.wound = true
			c.schedule(tb.P.Windup*delay, evAct, u, nil, 0, 0)
			return
		}
		if tb.P.Retarget > 0 && u.aim != v {
			had := u.aim != nil
			u.aim = v
			if had {
				c.schedule(tb.P.Retarget*delay, evAct, u, nil, 0, 0)
				return
			}
		}
		special := byCount
		if tb.P.AbilityTime > 0 && u.t.Hit != nil && !u.t.Lasting {
			if u.hits >= hitThreshold(u.t, u.i) {
				special, u.hits = abilityHit, 0
			} else {
				special = normalHit
				u.hits++
			}
		}
		if (tb.P.ShotBase > 0 || tb.P.ShotPerHex > 0) && d >= 2 && !hooking {
			c.schedule(tb.P.ShotBase+tb.P.ShotPerHex*float64(d), evShot, u, v, special, 0)
		} else {
			c.attack(u, v, targets, special)
		}
		if special == abilityHit {
			u.wound = false
			delay = pymax(0, u.t.AbilityTime-delay)
		}
		c.schedule(delay, evAct, u, nil, 0, 0)
	} else {
		c.schedule(.25, evAct, u, nil, 0, 0)
	}
}

func (c *combat) on(e event) {
	u := e.u
	switch e.kind {
	case evWarden, evForest, evRonin:
		var first, low *unit
		for _, w := range c.sides[e.side] {
			if !w.t.Mobile || e.kind == evForest && w.traits>>forest&1 == 0 {
				continue
			}
			if first == nil {
				first = w
			}
			if low == nil || w.hp/w.maximum < low.hp/low.maximum {
				low = w
			}
		}
		if first == nil {
			return
		}
		switch e.kind {
		case evForest:
			low.hidden = pymax(low.hidden, c.t+2)
			c.schedule(e.extra, evForest, nil, nil, e.side, e.extra)
		case evWarden:
			low.warden = true
			low.shield += low.maximum * .5 * tb.P.Shield
		case evRonin:
			at := c.ctx[e.side].Ronin
			for _, v := range c.area(1-e.side, at, 1<<20) {
				if math.Abs(tb.X[v.p]-tb.X[at]) <= .5 && tb.Dist[at][v.p] <= 8 {
					if c.hit(first, v, v.maximum*pymin(1.3, .25+.175*c.t), 0, true, 0, 0) && v.hp <= 0 {
						c.progress[e.side]++
					}
				}
			}
		}
		return
	case evBomb:
		c.bombs--
		stun := 2.
		if u.i == 3 {
			stun = 4
		}
		for _, w := range c.area(1-u.team, u.p, u.i+1) {
			c.hit(u, w, c.ability(u, float64(int(200)<<u.i), true), stun, false, 0, 0)
		}
		return
	case evPoison:
		v := e.v
		c.hit(u, v, c.ability(u, v.maximum*[4]float64{.01, .02, .03, .05}[u.i], false), 0, true, 0, 0)
		if e.side == 3 {
			v.poison--
		}
		return
	case evReturn:
		c.hit(u, e.v, u.power, 0, false, 0, 0)
		return
	case evShot:
		v := e.v
		if v.hp > 0 {
			for _, w := range c.sides[v.team] {
				if w == v {
					targets := c.enemies(u)
					if len(targets) == 0 {
						targets = []*unit{v}
					}
					c.attack(u, v, targets, e.side)
					return
				}
			}
		}
		return
	}
	if u.hp <= 0 {
		return
	}
	i := u.i
	switch e.kind {
	case evAct, evCast, evSnipe, evSpin:
		if c.t+1e-6 < u.stun {
			c.schedule(u.stun-c.t, e.kind, u, nil, 0, 0)
			return
		}
	}
	switch e.kind {
	case evAct:
		if u.hold > 0 {
			wait := u.hold
			u.hold = 0
			c.schedule(wait, evAct, u, nil, 0, 0)
		} else {
			c.act(u)
		}
	case evCast:
		if u.kind == miniPekka {
			c.cast(u, nil)
			return
		}
		for k := 0; k < 4; k++ {
			c.cast(u, c.enemies(u))
			if u.tiers[superstar] == 0 || c.rng.random() >= .5 || u.hp <= 0 {
				break
			}
		}
		if u.kind != theEcho {
			delay := u.t.Fixed[i] * tb.P.Timer
			if tb.P.AbilityTime > 0 && u.t.Timed {
				delay += u.t.AbilityTime
				if u.kind != royalGhost {
					u.hold += u.t.AbilityTime
				}
			}
			c.schedule(delay, evCast, u, nil, 0, 0)
		}
	case evSpin:
		for _, v := range c.area(1-u.team, u.p, 1+2*b2i(i == 3)) {
			c.hit(u, v, c.ability(u, u.power, false), 0, false, 0, 0)
		}
		c.schedule(.5, evSpin, u, nil, 0, 0)
	case evLava:
		c.hit(e.v, u, u.maximum*.1, 0, true, 0, 0)
		c.schedule(1, evLava, u, e.v, 0, 0)
	case evCurse:
		c.hit(u, u, u.maximum*curseShare, 0, true, 0, 0)
		c.schedule(curseTick, evCurse, u, nil, 0, 0)
	case evVolley:
		l, p := c.enemies(u), u.p
		sort.SliceStable(l, func(a, b int) bool { return tb.Dist[p][l[a].p] < tb.Dist[p][l[b].p] })
		for _, w := range l[:min(len(l), [4]int{2, 3, 4, 6}[i])] {
			c.hit(u, w, c.ability(u, .6*u.power, false), 0, false, 0, 0)
		}
	case evSnipe, evRocket:
		snipe := e.kind == evSnipe
		var v *unit
		for _, w := range c.enemies(u) {
			if d := tb.Dist[u.p][w.p]; (!snipe || d <= 6) && (v == nil || d > tb.Dist[u.p][v.p]) {
				v = w
			}
		}
		if v == nil {
			return
		}
		mult, stun := 2., 0.
		if snipe {
			stun = .5
			if i == 3 {
				mult = 3
			}
		}
		c.hit(u, v, c.ability(u, u.power*mult, false), stun, false, 0, 0)
		if snipe {
			u.uses++
		}
	case evCharge:
		if targets := c.enemies(u); len(targets) > 0 {
			v := nearest(targets, u.p)
			if p := c.free(v.p, false); p >= 0 {
				u.p = p
			}
			for _, w := range c.area(1-u.team, v.p, 1+b2i(i == 3)) {
				c.hit(u, w, c.ability(u, [4]float64{182, 273, 409, 613}[i], true), 1.5, false, 0, 0)
			}
		}
	}
}

func alive(team []*unit) bool {
	for _, v := range team {
		if v.t.Mobile || v.power != 0 || v.kind == theEcho || v.kind == tombstone {
			return true
		}
	}
	return false
}

func proxyItem(t *troop, rng *mt) uint32 {
	var cum [16]float64
	total := 0.
	for k, w := range t.ProxyW {
		total += w
		cum[k] = total
	}
	x := rng.random() * total
	k := 0
	for k < len(t.proxy)-1 && x >= cum[k] {
		k++
	}
	return t.proxy[k]
}

func (c *combat) run(teams *[2][]spawn, ctx *[2]sideIn, mod string, seed int64) {
	c.rng.seed(seed)
	c.ctx, c.lastStand, c.t = ctx, mod == "last_stand", 0
	c.elixir, c.progress, c.defeated = [2]int{}, [2]int{}, [2]int{}
	c.gain, c.first = [2]float64{}, [2]string{}
	c.queue, c.serial, c.bombs, c.used, c.buf = c.queue[:0], 0, 0, 0, c.buf[:0]
	c.sides[0], c.sides[1] = c.sides[0][:0], c.sides[1][:0]
	for side := range teams {
		x := &ctx[side]
		var counts [nTraits]int
		var itemRng *mt
		for k := range teams[side] {
			s := teams[side][k]
			if s.items&unknownItem != 0 {
				if itemRng == nil {
					itemRng = &mt{}
					itemRng.seed(seed*7919 + 31*int64(side) + 5)
				}
				s.items = s.items&^unknownItem | proxyItem(s.t, itemRng)
			}
			u := c.newUnit(side, s)
			known := false
			for _, w := range c.sides[side] {
				known = known || w.t == u.t
			}
			c.sides[side] = append(c.sides[side], u)
			if !known {
				for tr := range counts {
					counts[tr] += int(u.traits >> tr & 1)
				}
			}
		}
		if x.Ruler == "goblin_queen" {
			counts[goblin]++
		}
		if x.Ruler == "barbarian_king" {
			counts[clan]++
		}
		var captain *unit
		for _, u := range c.sides[side] {
			if u.t.Troop && (captain == nil || u.i > captain.i || u.i == captain.i &&
				(u.t.Cost > captain.t.Cost || u.t.Cost == captain.t.Cost && u.hp > captain.hp)) {
				captain = u
			}
		}
		for _, u := range c.sides[side] {
			for tr := range counts {
				if u.traits>>tr&1 != 0 {
					u.tiers[tr] = min(3, counts[tr]/2)
				}
			}
			if u == captain && counts[ace] >= 2 {
				u.tiers[ace] = min(3, counts[ace]/2)
			}
			a := u.effect(ace, .08, .15, .30)
			if u == captain {
				a *= 3
			}
			u.drain = a
			u.bonus = a + u.effect(noble, .15, .30, .60)
			u.haste = u.effect(forest, .15, .30, .60)
			if x.Ruler == "barbarian_king" {
				u.haste += .15 * x.Losses
				u.moveBonus += .15 * x.Losses
			}
			if u.traits>>undead&1 != 0 {
				u.maximum *= 1 + x.Undead
				u.hp, u.bonus = u.maximum, u.bonus+x.Undead
			}
			u.shield = u.maximum * u.effect(tank, .5, 1, 2)
			u.shield *= tb.P.Shield
			if u.tile == tileInvisible {
				u.hidden = 5
			}
			if u.tile == tileCursed {
				c.schedule(curseTick, evCurse, u, nil, 0, 0)
			}
			if u.items&pekkasSword != 0 {
				u.bonus += .5
				u.drain += .3
			}
			if u.items&princesLance != 0 {
				u.bonus += .1
			}
			if u.items&valkyriesAxe != 0 {
				u.bonus += .1
			}
			if u.items&dagger != 0 {
				u.bonus += .2
			}
			if u.items&jar != 0 {
				u.haste += .1
			}
			if u.items&blessing != 0 {
				u.shield += .1 * u.maximum * tb.P.Shield
			}
			if u.items&maidensShield != 0 {
				u.shield += .1 * u.maximum * tb.P.Shield
			}
			if u.t.Fixed != nil {
				delay := u.t.Fixed[u.i] * tb.P.Timer
				if n := u.tiers[superstar]; n != 0 {
					delay *= 1 - float64(n)/3
				}
				c.schedule(delay, evCast, u, nil, 0, 0)
			}
			if u.t.Hit != nil {
				u.hits = int(float64(hitThreshold(u.t, u.i)*u.tiers[superstar]) / 3)
			}
		}
		if captain != nil && mod == "monster_drink" {
			var low *unit
			for _, u := range c.sides[side] {
				if u.t.Troop && (low == nil || u.hp < low.hp) {
					low = u
				}
			}
			low.maximum *= 2
			low.hp *= 2
			low.bonus += .5
		}
		if n := counts[forest]; n >= 2 {
			interval := [3]float64{4.5, 3.5, 2.5}[min(3, n/2)-1]
			c.schedule(interval, evForest, nil, nil, side, interval)
		}
		if x.Ruler == "grand_warden" {
			c.schedule(5, evWarden, nil, nil, side, 0)
			c.schedule(15, evWarden, nil, nil, side, 0)
		}
		if x.Ruler == "ronin" {
			c.schedule(6, evRonin, nil, nil, side, 0)
		}
	}

	order := append(append(make([]*unit, 0, 48), c.sides[0]...), c.sides[1]...)
	for i := len(order) - 1; i > 0; i-- {
		j := c.rng.below(i + 1)
		order[i], order[j] = order[j], order[i]
	}
	if tb.P.TempoJitter > 0 {
		for _, u := range order {
			u.tempo = math.Exp(c.rng.gauss(tb.P.TempoJitter))
		}
	}
	for _, u := range order {
		if u.tile == tileJump || u.tiers[assassin] != 0 {
			busy := c.busy()
			for _, h := range tb.Jump[u.team][u.p%5] {
				if busy>>h&1 == 0 {
					u.p = h
					break
				}
			}
		}
		if u.kind == musketeer {
			c.schedule(0, evSnipe, u, nil, 0, 0)
			c.schedule(.3, evSnipe, u, nil, 0, 0)
			c.schedule(.6, evSnipe, u, nil, 0, 0)
		}
		if u.kind == darkPrince {
			c.schedule(0, evCharge, u, nil, 0, 0)
		}
		if u.power != 0 {
			delay := 0.
			switch {
			case u.kind == xBow:
				delay = 12
			case tb.P.Windup > 0:
				u.wound = true
				delay = tb.P.Windup * u.interval * u.tempo / u.speed(0, false)
				if u.kind == musketeer {
					delay += .6
				}
			case u.kind == musketeer:
				delay = .85
			default:
				delay = tb.P.First / u.speed(0, false)
			}
			if tb.P.StartJitter > 0 {
				delay += tb.P.StartJitter * c.rng.random()
			}
			c.schedule(delay, evAct, u, nil, 0, 0)
		}
	}
	for len(c.queue) > 0 && (c.bombs != 0 || alive(c.sides[0]) && alive(c.sides[1])) {
		e := c.pop()
		c.t = pymin(e.t, 30)
		if e.t > 30 {
			break
		}
		c.buf = c.buf[:0]
		c.on(e)
	}
}

func (c *combat) left(side int) (n int) {
	for _, v := range c.sides[side] {
		n += b2i(v.t.Troop)
	}
	return
}

func (c *combat) delta() int {
	won, lost := alive(c.sides[0]), alive(c.sides[1])
	if won == lost {
		return 0
	}
	if won {
		return 1 + c.left(0)
	}
	return -1 - c.left(1)
}

// ---------------------------------------------------------------- requests

type request struct {
	Ours   [][]unitIn `json:"ours"`   // teams to try
	Theirs [][]unitIn `json:"theirs"` // one board for all of them, or one for each
	Ctx    [2]sideIn  `json:"ctx"`
	Mod    string     `json:"mod"`
	Seed   int64      `json:"seed"`
	N      int        `json:"n"`
	Full   bool       `json:"full"`
}

type report struct {
	Win   []float64 `json:"win"`   // share of fights won, a draw is half
	Delta []float64 `json:"delta"` // mean health swing
	Full  [][]any   `json:"full,omitempty"`
	Error string    `json:"error,omitempty"`
}

func roster(in []unitIn) ([]spawn, error) {
	out := make([]spawn, 0, len(in))
	for _, r := range in {
		t := tb.Units[r.T]
		if t == nil || r.I < 0 || r.I > 3 || r.P < 0 || r.P > 39 {
			return nil, fmt.Errorf("bad unit %+v", r)
		}
		tile, ok := tileNames[r.Tile]
		if !ok {
			return nil, fmt.Errorf("bad tile %q", r.Tile)
		}
		s := spawn{t: t, i: r.I, p: r.P, scale: r.Scale, traits: t.traits, tile: tile}
		for _, g := range r.Items {
			s.items |= itemNames[g]
			if name, found := strings.CutSuffix(g, "_emblem"); found {
				if k, ok := traitNames[name]; ok {
					s.traits |= 1 << k
				}
			}
		}
		out = append(out, s)
	}
	return out, nil
}

var workers []*combat

func answer(q *request) (rep report) {
	if q.N < 1 || len(q.Theirs) != 1 && len(q.Theirs) != len(q.Ours) {
		return report{Error: "bad request"}
	}
	for s := range q.Ctx {
		if q.Ctx[s].Shield == "" {
			q.Ctx[s].Shield = "rage"
		}
	}
	teams := make([][2][]spawn, len(q.Ours))
	for k := range teams {
		var err error
		if teams[k][0], err = roster(q.Ours[k]); err == nil {
			teams[k][1], err = roster(q.Theirs[k%len(q.Theirs)])
		}
		if err != nil {
			return report{Error: err.Error()}
		}
	}
	rep.Win, rep.Delta = make([]float64, len(teams)), make([]float64, len(teams))
	if q.Full {
		rep.Full = make([][]any, len(teams)*q.N)
	}
	const chunk = 8
	jobs := int64(len(teams) * ((q.N + chunk - 1) / chunk))
	per := int64((q.N + chunk - 1) / chunk)
	var next atomic.Int64
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, c := range workers[:min(len(workers), int(jobs))] {
		wg.Add(1)
		go func(c *combat) {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					mu.Lock()
					rep.Error = fmt.Sprint(r)
					mu.Unlock()
				}
			}()
			for {
				j := next.Add(1) - 1
				if j >= jobs {
					return
				}
				k, from := int(j/per), int(j%per)*chunk
				win, sum := 0., 0
				for f := from; f < min(q.N, from+chunk); f++ {
					c.run(&teams[k], &q.Ctx, q.Mod, q.Seed+int64(f))
					d := c.delta()
					sum += d
					if d > 0 {
						win++
					} else if d == 0 {
						win += .5
					}
					if q.Full {
						rep.Full[k*q.N+f] = []any{d, math.Ceil(c.t * tb.Tps), c.left(0), c.left(1), c.t,
							c.first, c.elixir, c.progress, c.gain, c.defeated}
					}
				}
				mu.Lock()
				rep.Win[k] += win
				rep.Delta[k] += float64(sum)
				mu.Unlock()
			}
		}(c)
	}
	wg.Wait()
	for k := range teams {
		rep.Win[k] /= float64(q.N)
		rep.Delta[k] /= float64(q.N)
	}
	return
}

func main() {
	n := 4
	if len(os.Args) > 1 {
		if v, err := strconv.Atoi(os.Args[1]); err == nil {
			n = v
		}
	}
	n = max(1, min(n, runtime.NumCPU()))
	runtime.GOMAXPROCS(n)
	in, out := bufio.NewReaderSize(os.Stdin, 1<<20), bufio.NewWriter(os.Stdout)
	enc := json.NewEncoder(out)
	reply := func(v any) {
		enc.Encode(v)
		out.Flush()
	}
	first, err := in.ReadBytes('\n')
	if err == nil {
		if err = json.Unmarshal(first, &tb); err == nil {
			err = prepare()
		}
	}
	if err != nil {
		reply(report{Error: err.Error()})
		os.Exit(1)
	}
	for k := 0; k < n; k++ {
		workers = append(workers, &combat{pool: make([]unit, 128)})
	}
	reply(map[string]int{"ready": n})
	for {
		text, err := in.ReadBytes('\n')
		if err != nil {
			return
		}
		var q request
		if err := json.Unmarshal(text, &q); err != nil {
			reply(report{Error: err.Error()})
			continue
		}
		reply(answer(&q))
	}
}
