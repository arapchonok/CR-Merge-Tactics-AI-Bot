// Self-play trainer for the purchase planner.
//
// It plays an abstract Merge Tactics match: roster, elixir, a persistent shop, the shared pool,
// merges, sales, quests and HP. Fights use the learned board values (win logit), and rivals bring
// recorded boards. A small network learns the expected trophies of the state left after a purchase
// (TD(lambda) on afterstates), so buying, selling and stopping are judged by the whole match.
//
//	go run . -game ../../runs/planner/game.json -out ../../runs/planner/net.json -minutes 5
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime/pprof"
	"sort"
	"strings"
	"sync"
	"time"
)

type OppBoard struct {
	P, L float64
	Held [][2]int
}
type Game struct {
	Names      []string
	Cost       []int
	Locked     []bool
	Traits     [][]int
	Unit       [][]float64
	Front      []bool
	Trait      [][]float64
	FrontBonus float64 `json:"front_bonus"`
	Dagger     float64
	Item       float64
	Shift      []float64
	Opp        [][]OppBoard
	Damage     [][][]float64
}

const (
	NT     = 29
	ROUNDS = 11
	BENCH  = 5
)

var g Game
var stab, spear, dart, machine = -1, -1, -1, -1

// Trophies of places 1-4 on Dec 22 (+28, +15, -10, -20) over 30.
var utility = [5]float64{0, .93333, .5, -.33333, -.66667}

// Mean strength of the rivals of a match in standard deviations, drawn from this range.
var shiftLo, shiftHi = 0., .8
var budget = [12]float64{0, 13, 20, 25, 30, 35, 40, 45, 45, 45, 45, 45}

// Seconds of a purchase and of a sale, and the reserve for fielding the team.
var tBuy, tSell = .7, .85
var tItem = 1.6 // to take an item off a unit and to put it on another

const tBase = 5.0

func refund(t, s int) int {
	r := g.Cost[t]<<s - 1
	if r < 1 {
		r = 1
	}
	if t == spear {
		r += 1 << s
	}
	return r
}

// Roster: bit s of m[t] is one unit of troop t at star s+1. Equal units always merge.
type Roster struct {
	M     [NT]uint8
	Units int
}

func (r *Roster) add(t, s int) int {
	merges := 0
	for s < 3 && r.M[t]>>s&1 == 1 {
		r.M[t] &^= 1 << s
		r.Units--
		s++
		merges++
	}
	if r.M[t]>>s&1 == 0 {
		r.M[t] |= 1 << s
		r.Units++
	}
	return merges
}
func (r *Roster) del(t, s int) { r.M[t] &^= 1 << s; r.Units-- }

// Highest value of a trait per unit when a roster has this many units of it: the bound of the team search.
var traitShare [12][14]float64

// The tables of the game without slices.
var (
	troopTraits [NT][2]uint8
	troopValue  [NT][4]float64
	troopFront  [NT]float64 // the bonus of a front line
	traitStep   [12][14]float64
	traitBase   float64
)

func bounds() {
	traitBase = 0
	for x, v := range g.Trait {
		traitBase += v[0]
		for n := 1; n < len(v); n++ {
			traitStep[x][n-1] = v[n] - v[n-1]
		}
	}
	for t := range troopTraits {
		copy(troopValue[t][:], g.Unit[t])
		troopTraits[t] = [2]uint8{uint8(g.Traits[t][0]), uint8(g.Traits[t][1])}
		troopFront[t] = 0
		if g.Front[t] {
			troopFront[t] = g.FrontBonus
		}
	}
	for x, v := range g.Trait {
		for n := 1; n < len(traitShare[x]); n++ {
			traitShare[x][n] = traitShare[x][n-1]
			if n < len(v) {
				traitShare[x][n] = max(traitShare[x][n], (v[n]-v[0])/float64(n))
			}
		}
	}
}

type cand struct {
	t       int
	v, most float64 // value alone, and with the largest share of its traits
}

// Best legal team: distinct troops, at most cap, unit values + trait tiers + a front line.
func board(r *Roster, cap int) (float64, uint32) {
	var s search
	s.sort(&r.M)
	return s.team(cap), s.mask
}

type search struct {
	c    [NT]cand
	pre  [NT + 1]float64
	n    int
	cnt  [12]uint8
	best float64
	mask uint32
}

// The troops of a roster, those that can add most first.
func (s *search) sort(m *[NT]uint8) {
	var own [12]uint8
	var us [NT]int8
	n := 0
	for t, x := range m {
		if x != 0 {
			us[n] = int8(t)
			n++
			own[troopTraits[t][0]]++
			own[troopTraits[t][1]]++
		}
	}
	for k, t := range us[:n] {
		a, b := troopTraits[t][0], troopTraits[t][1]
		x := cand{t: int(t), v: troopValue[t][top(m[t])]}
		x.most = x.v + traitShare[a][own[a]] + traitShare[b][own[b]]
		i := k
		for ; i > 0 && x.most > s.c[i-1].most; i-- {
			s.c[i] = s.c[i-1]
		}
		s.c[i] = x
	}
	s.pre[0] = 0
	for i := 0; i < n; i++ {
		s.pre[i+1] = s.pre[i] + s.c[i].most
	}
	s.n = n
}

func (s *search) team(cap int) float64 {
	if s.n == 0 {
		return 0
	}
	s.best, s.mask = -1e9, 0
	s.rec(0, min(cap, s.n), traitBase, traitBase+g.FrontBonus, 0, 0)
	return s.best
}

// sum: the units taken so far with their traits; most: the same with the largest shares.
func (s *search) rec(i, left int, sum, most float64, mask uint32, front float64) {
	for ; s.n-i >= left && most+s.pre[i+left]-s.pre[i] > s.best; i++ {
		x := &s.c[i]
		a, b := troopTraits[x.t][0], troopTraits[x.t][1]
		d := sum + x.v + traitStep[a][s.cnt[a]] + traitStep[b][s.cnt[b]]
		f := max(front, troopFront[x.t])
		if left == 1 {
			if d+f > s.best {
				s.best, s.mask = d+f, mask|1<<x.t
			}
			continue
		}
		s.cnt[a]++
		s.cnt[b]++
		s.rec(i+1, left-1, d, most+x.most, mask|1<<x.t, f)
		s.cnt[a]--
		s.cnt[b]--
	}
}

type State struct {
	R                    Roster
	Elixir, Round        int
	Time                 float64
	Shop                 [3]int8
	HP                   [4]int // seat 0 is ours
	Fast, Claimed        int
	Extra                int // team size bonus
	Steady, MergeCharges int
	Bonus                float64 // items from quests
	Unlocked             uint32
	Hidden               bool // Mystery Shop: the third card lies face down
	Smart                bool // Smart Trade: every troop sold pays one more elixir next round
	Pending              int  // elixir that comes with the next round
}

func (s *State) cap() int {
	c := s.Round + 1
	if c > 6 {
		c = 6
	}
	return c + s.Extra
}

// ---------------------------------------------------------------- features
const (
	fStop   = 0
	fRound  = 1
	fUnits  = fRound + ROUNDS
	fElixir = fUnits + NT*4
	fTime   = fElixir + 24
	fHP     = fTime + 10
	fRival  = fHP + 11
	fShop   = fRival + 33
	fFast   = fShop + NT
	fMisc   = fFast + 5
	fL      = fMisc + 8
	fSpace  = fL + 48
	NIN     = fSpace + 13
)

type Feat struct {
	I [80]int16
	V [80]float32
	N int
}

func (f *Feat) put(i int, v float64) { f.I[f.N] = int16(i); f.V[f.N] = float32(v); f.N++ }
func clamp(x, lo, hi int) int {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

func ramp(f *Feat, base, n int, x float64) { // piecewise-linear one-hot over n knots
	if x < 0 {
		x = 0
	}
	if x > float64(n-1) {
		x = float64(n - 1)
	}
	i := int(x)
	if i >= n-1 {
		i = n - 2
	}
	u := x - float64(i)
	f.put(base+i, 1-u)
	if u > 0 {
		f.put(base+i+1, u)
	}
}

func features(s *State, stop bool, f *Feat) {
	featuresWith(s, stop, f, func(r *Roster, cap int) float64 { l, _ := board(r, cap); return l })
}

func featuresWith(s *State, stop bool, f *Feat, board func(*Roster, int) float64) {
	f.N = 0
	if stop {
		f.put(fStop, 1)
		for _, t := range s.Shop {
			if t >= 0 {
				f.put(fShop+int(t), 1)
			}
		}
	} else {
		ramp(f, fTime, 10, s.Time/5)
	}
	f.put(fRound+clamp(s.Round, 1, ROUNDS)-1, 1)
	for t := 0; t < NT; t++ {
		for m, k := s.R.M[t], 0; m != 0; m, k = m>>1, k+1 {
			if m&1 == 1 {
				f.put(fUnits+t*4+k, 1)
			}
		}
	}
	f.put(fElixir+clamp(s.Elixir, 0, 23), 1)
	f.put(fHP+clamp(s.HP[0], 0, 10), 1)
	h := [3]int{s.HP[1], s.HP[2], s.HP[3]}
	if h[0] < h[1] {
		h[0], h[1] = h[1], h[0]
	}
	if h[1] < h[2] {
		h[1], h[2] = h[2], h[1]
	}
	if h[0] < h[1] {
		h[0], h[1] = h[1], h[0]
	}
	for i, x := range h {
		f.put(fRival+i*11+clamp(x, 0, 10), 1)
	}
	f.put(fFast+clamp(s.Fast, 0, 4), 1)
	if s.Extra > 0 {
		f.put(fMisc, float64(s.Extra))
	}
	if s.Steady > 0 {
		f.put(fMisc+1, float64(s.Steady)/5)
	}
	if s.MergeCharges > 0 {
		f.put(fMisc+2, float64(s.MergeCharges)/10)
	}
	if s.Bonus > 0 {
		f.put(fMisc+3, s.Bonus)
	}
	c := s.cap()
	l := board(&s.R, c)
	f.put(fMisc+4, l/10)
	ramp(f, fL, 24, l)
	if c < 6 {
		l2 := board(&s.R, c+1)
		f.put(fMisc+5, l2/10)
		l = l2
	}
	ramp(f, fL+24, 24, l)
	f.put(fSpace+clamp(s.R.Units, 0, 12), 1)
}

// ---------------------------------------------------------------- network
const H = 128

type Net struct {
	A [NIN][H]float32
	B [H]float32
	C [H]float32
	D float32
}

func (n *Net) init(r *rand.Rand) {
	for i := range n.A {
		for j := range n.A[i] {
			n.A[i][j] = float32(r.NormFloat64() * .12)
		}
	}
	for j := range n.C {
		n.C[j] = float32(r.NormFloat64() * .05)
	}
}
func (n *Net) hidden(f *Feat, h *[H]float32) {
	*h = n.B
	for k := 0; k < f.N; k++ {
		a, v := &n.A[f.I[k]], f.V[k]
		for j := 0; j < H; j += 4 {
			h[j] += a[j] * v
			h[j+1] += a[j+1] * v
			h[j+2] += a[j+2] * v
			h[j+3] += a[j+3] * v
		}
	}
}
func (n *Net) value(f *Feat) float64 {
	var h [H]float32
	n.hidden(f, &h)
	o := n.D
	for j, x := range h {
		if x > 0 {
			o += x * n.C[j]
		}
	}
	return float64(o)
}

// ---------------------------------------------------------------- match
type Move struct {
	Buy  int // shop slot, -1 stops
	Sell [2][2]int
	NS   int
}

type Match struct {
	S     State
	r     *rand.Rand
	Held  [4][NT]int // copies held by rivals
	Mine  [NT]int    // our copies taken from the pool
	Skill [4]float64
	L     [4]float64
	Noise float64
	Rich  int
	Trace func(kind string, m Move, s *State)
	Ls    [ROUNDS + 1]float64
	Lost  [ROUNDS + 1]int8
	Last  int
	Buys  [ROUNDS + 1]int
	shift float64
	dead  []int // elimination order
	buf   []Move
}

func capacity(t int) int {
	switch g.Cost[t] {
	case 2:
		return 8
	case 3:
		return 6
	}
	return 4
}
func (m *Match) left(t int) int {
	if g.Locked[t] && m.S.Unlocked>>t&1 == 0 {
		return 0
	}
	n := capacity(t) - m.Mine[t]
	for i := 1; i < 4; i++ {
		n -= m.Held[i][t]
	}
	return n
}
func (m *Match) roll() {
	var av [NT]int
	n := 0
	for t := 0; t < NT; t++ {
		if m.left(t) > 0 {
			av[n] = t
			n++
		}
	}
	for i := 0; i < 3; i++ {
		m.S.Shop[i] = -1
		if n > 0 {
			k := m.r.Intn(n)
			m.S.Shop[i] = int8(av[k])
			av[k] = av[n-1]
			n--
		}
	}
}
func (m *Match) gain(merges int) {
	m.S.Elixir += merges
	k := merges
	if k > m.S.MergeCharges {
		k = m.S.MergeCharges
	}
	m.S.Elixir += k
	m.S.MergeCharges -= k
}
func (m *Match) give(t, s int) { // a free unit
	if m.S.R.Units >= m.S.cap()+BENCH && m.S.R.M[t]>>s&1 == 0 {
		m.S.Elixir += refund(t, s)
		return
	}
	m.gain(m.S.R.add(t, s))
}

func apply(s *State, mv Move) {
	for i := 0; i < mv.NS; i++ {
		t, k := mv.Sell[i][0], mv.Sell[i][1]
		s.R.del(t, k)
		s.Elixir += refund(t, k)
		s.Time -= tSell
		if s.Smart {
			s.Pending++
		}
	}
	t := int(s.Shop[mv.Buy])
	if s.Hidden && mv.Buy == 2 {
		s.Elixir -= hiddenCost
	} else {
		s.Elixir -= g.Cost[t]
	}
	n := s.R.add(t, 0)
	s.Elixir += n
	if n > s.MergeCharges {
		s.Elixir += s.MergeCharges
		s.MergeCharges = 0
	} else {
		s.Elixir += n
		s.MergeCharges -= n
	}
	s.Time -= tBuy
}

// Legal purchases. Sales are listed only when elixir or bench space needs them.
func moves(s *State, out []Move) []Move {
	out = out[:0]
	if s.Time < tBuy {
		return out
	}
	var us [2 * NT][2]int
	n := 0
	for t := 0; t < NT; t++ {
		for k := 0; k < 4; k++ {
			if s.R.M[t]>>k&1 == 1 {
				us[n] = [2]int{t, k}
				n++
			}
		}
	}
	space := s.cap() + BENCH
	for b := 0; b < 3; b++ {
		if s.Shop[b] < 0 {
			continue
		}
		t := int(s.Shop[b])
		cost := g.Cost[t]
		if s.Hidden && b == 2 {
			t, cost = -1, hiddenCost
		} else if s.R.M[t] == 15 {
			continue
		}
		merge := t >= 0 && s.R.M[t]&1 == 1
		short := cost - s.Elixir
		full := !merge && s.R.Units >= space
		if short <= 0 && !full {
			out = append(out, Move{Buy: b})
			continue
		}
		if s.Time < tBuy+tSell {
			continue
		}
		for i := 0; i < n; i++ {
			if us[i][0] == t {
				continue
			}
			ri := refund(us[i][0], us[i][1])
			if short <= ri {
				out = append(out, Move{Buy: b, NS: 1, Sell: [2][2]int{us[i]}})
			} else if s.Time > tBuy+2*tSell {
				for j := i + 1; j < n; j++ {
					if us[j][0] != t && short <= ri+refund(us[j][0], us[j][1]) && refund(us[j][0], us[j][1]) < short {
						out = append(out, Move{Buy: b, NS: 2, Sell: [2][2]int{us[i], us[j]}})
					}
				}
			}
		}
	}
	return out
}

type Policy func(m *Match, mv []Move) (Move, bool)

func (m *Match) quest() {
	s := &m.S
	th := [3]int{1, 2, 4}
	for s.Claimed < 3 && s.Fast >= th[s.Claimed] {
		tier := s.Claimed
		s.Claimed++
		// Two of the options are offered; take the earlier one in this order.
		var a, b = m.r.Intn(5), 0
		for b = m.r.Intn(5); b == a; b = m.r.Intn(5) {
		}
		m.grant(tier, min(a, b))
	}
}

func (m *Match) grant(tier, a int) {
	s := &m.S
	copyOf := func() {
		var o [NT]int
		n := 0
		for t := 0; t < NT; t++ {
			if s.R.M[t] != 0 && (tier > 0 || g.Cost[t] == 2) && (tier > 1 || g.Cost[t] <= 4) {
				o[n] = t
				n++
			}
		}
		if n > 0 {
			m.give(o[m.r.Intn(n)], tier)
		}
	}
	recruit := func() {
		var o [NT]int
		n := 0
		for t := 0; t < NT; t++ {
			if g.Locked[t] && s.Unlocked>>t&1 == 0 {
				o[n] = t
				n++
			}
		}
		if n > 0 {
			t := o[m.r.Intn(n)]
			s.Unlocked |= 1 << t
			m.give(t, tier)
		}
	}
	switch tier {
	case 0:
		switch a {
		case 0:
			s.Steady = 5
		case 1:
			s.Elixir += 3
		case 2:
			copyOf()
		case 3:
			s.Bonus += g.Item
		default:
			recruit()
		}
	case 1:
		switch a {
		case 0:
			s.MergeCharges += 10
		case 1:
			recruit()
		case 2:
			copyOf()
		default:
			s.Bonus += .4
		}
	default:
		switch a {
		case 0, 1:
			recruit()
		case 2:
			s.Extra++
		case 3:
			copyOf()
		default:
			s.Bonus += .8
		}
	}
}

func sig(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func damage(r *rand.Rand, n int, margin float64) int {
	b := 0
	for _, e := range [4]float64{-3, -1.5, -.5, .5} {
		if margin > e {
			b++
		}
	}
	u := r.Float64()
	for d, p := range g.Damage[clamp(n, 1, 7)][b] {
		if u < p {
			return d
		}
		u -= p
	}
	return 2
}

// Play one match. record receives every afterstate and its value.
func (m *Match) play(pol Policy, record func(s *State, stop bool)) int {
	m.begin()
	for rnd := 1; rnd <= ROUNDS && m.open(rnd); rnd++ {
		m.shop(pol, record)
		if place := m.battle(); place > 0 {
			return place
		}
	}
	return m.standing()
}

// Go on from a purchase that has just been made, or from the end of the shopping phase.
func (m *Match) resume(pol Policy, stopped bool) int {
	none := func(*State, bool) {}
	if !stopped {
		m.shop(pol, none)
	}
	if place := m.battle(); place > 0 {
		return place
	}
	for rnd := m.Last + 1; rnd <= ROUNDS && m.open(rnd); rnd++ {
		m.shop(pol, none)
		if place := m.battle(); place > 0 {
			return place
		}
	}
	return m.standing()
}

func (m *Match) begin() {
	r := m.r
	s := &m.S
	s.HP = [4]int{10, 10, 10, 10}
	s.Elixir = 5
	m.shift = shiftLo + (shiftHi-shiftLo)*r.Float64()
	for i := 1; i < 4; i++ {
		m.Skill[i] = r.NormFloat64()
	}
	m.Noise = r.NormFloat64() * .3
	if r.Float64() < .3 {
		m.Rich = 1 + r.Intn(3)
	}
	var st []int
	for t := 0; t < NT; t++ {
		if g.Cost[t] == 2 && !g.Locked[t] {
			st = append(st, t)
		}
	}
	s.R.add(st[r.Intn(len(st))], 0)
	m.buf = make([]Move, 0, 64)
}

// Income and rivals of a round. False when the match is over.
func (m *Match) open(rnd int) bool {
	r, s := m.r, &m.S
	alive := 0
	for _, h := range s.HP {
		if h > 0 {
			alive++
		}
	}
	if alive <= 1 {
		return false
	}
	m.Last = rnd
	s.Round = rnd
	if rnd > 1 {
		s.Elixir += 5 + s.Pending
		s.Pending = 0
	}
	if m.Rich > 0 {
		s.Elixir += r.Intn(m.Rich + 1)
	}
	if s.Steady > 0 {
		s.Steady--
		s.Elixir++
	}
	rows := g.Opp[clamp(rnd, 1, 8)]
	for i := 1; i < 4; i++ {
		m.Held[i] = [NT]int{}
		if s.HP[i] <= 0 {
			continue
		}
		z := m.shift + math.Sqrt(.5)*m.Skill[i] + math.Sqrt(.5)*r.NormFloat64()
		q := .5 * math.Erfc(-z/math.Sqrt2)
		k := clamp(int(q*float64(len(rows)))+r.Intn(5)-2, 0, len(rows)-1)
		m.L[i] = rows[k].L
		for _, h := range rows[k].Held {
			m.Held[i][h[0]] += h[1]
		}
	}
	if rnd == 1 {
		m.roll()
	}
	s.Time = budget[rnd] - tBase
	return true
}

func (m *Match) shop(pol Policy, record func(s *State, stop bool)) {
	s := &m.S
	for {
		m.buf = moves(s, m.buf)
		mv, ok := pol(m, m.buf)
		if !ok {
			break
		}
		if m.Trace != nil {
			m.Trace("buy", mv, s)
		}
		m.take(mv)
		m.Buys[s.Round]++
		record(s, false)
		m.roll()
	}
	record(s, true)
	if m.Trace != nil {
		m.Trace("stop", Move{Buy: -1}, s)
	}
}

func (m *Match) take(mv Move) {
	for i := 0; i < mv.NS; i++ {
		t := mv.Sell[i][0]
		m.Mine[t] = max(0, m.Mine[t]-1<<mv.Sell[i][1])
	}
	m.Mine[int(m.S.Shop[mv.Buy])]++
	apply(&m.S, mv)
}

// The fights of a round and what they bring. Returns our place when the match is over for us.
func (m *Match) battle() int {
	r, s, rnd := m.r, &m.S, m.Last
	{
		l, bm := board(&s.R, s.cap())
		m.Ls[rnd] = l + g.Dagger + s.Bonus
		n := clamp(rnd+1, 1, 6)
		var ids []int
		for i, h := range s.HP {
			if h > 0 {
				ids = append(ids, i)
			}
		}
		r.Shuffle(len(ids), func(i, j int) { ids[i], ids[j] = ids[j], ids[i] })
		hit := [4]int{}
		fight := func(a, b int, ghost bool) {
			var x float64
			if a == 0 || b == 0 {
				o := a + b
				x = m.Ls[rnd] - m.L[o] + g.Shift[clamp(rnd, 1, 8)] + m.Noise
				if b == 0 {
					x = -x
				}
			} else {
				x = m.L[a] - m.L[b]
			}
			if r.Float64() < sig(x) {
				if !ghost {
					hit[b] = damage(r, n, -x)
				}
				if a == 0 && r.Float64() < .6 {
					s.Fast++
				}
			} else {
				hit[a] = damage(r, n, x)
				if b == 0 && r.Float64() < .6 {
					s.Fast++
				}
			}
		}
		if len(ids) == 4 {
			fight(ids[0], ids[1], false)
			fight(ids[2], ids[3], false)
		} else if len(ids) == 3 {
			fight(ids[0], ids[1], false)
			fight(ids[2], m.dead[len(m.dead)-1], true)
		} else {
			fight(ids[0], ids[1], false)
		}
		m.Lost[rnd] = 1
		if hit[0] > 0 {
			m.Lost[rnd] = 2
		}
		// goblins
		if stab >= 0 && bm>>stab&1 == 1 {
			k := 3
			for s.R.M[stab]>>k&1 == 0 {
				k--
			}
			if r.Float64() < .6 {
				s.Elixir += 1 << k
			}
		}
		gob := 0
		for _, t := range []int{stab, spear, dart, machine} {
			if t >= 0 && bm>>t&1 == 1 {
				gob++
			}
		}
		if gob >= 2 {
			m.give([]int{stab, spear, dart}[r.Intn(3)], 0)
		}
		if gob >= 4 {
			m.give([]int{dart, machine}[r.Intn(2)], 0)
		}
		m.quest()
		var fell []int
		for i := range s.HP {
			if s.HP[i] > 0 {
				s.HP[i] -= hit[i]
				if s.HP[i] <= 0 {
					fell = append(fell, i)
				}
			}
		}
		sort.Slice(fell, func(a, b int) bool { return s.HP[fell[a]] < s.HP[fell[b]] })
		m.dead = append(append([]int(nil), m.dead...), fell...)
		if s.HP[0] <= 0 {
			for i, x := range m.dead {
				if x == 0 {
					return 4 - i
				}
			}
		}
	}
	return 0
}

func (m *Match) standing() int {
	s, place := &m.S, 1
	for i := 1; i < 4; i++ {
		if s.HP[i] > s.HP[0] || s.HP[i] == s.HP[0] && m.r.Intn(2) == 0 {
			place++
		}
	}
	return place
}

func netPolicy(n *Net, eps float64, explored *bool) Policy {
	return func(m *Match, mv []Move) (Move, bool) {
		var f Feat
		if explored != nil {
			*explored = false
			if len(mv) > 0 && m.r.Float64() < eps {
				*explored = true
				return mv[m.r.Intn(len(mv))], true
			}
		}
		features(&m.S, true, &f)
		best, bi := n.value(&f), -1
		for i := range mv {
			c := m.S
			apply(&c, mv[i])
			features(&c, false, &f)
			if v := n.value(&f); v > best {
				best, bi = v, i
			}
		}
		if bi < 0 {
			return Move{Buy: -1}, false
		}
		return mv[bi], true
	}
}

// The old habit in this model: spend while the team or a merge improves.
func greedy(m *Match, mv []Move) (Move, bool) {
	base, _ := board(&m.S.R, m.S.cap())
	best, bi := .15, -1
	for i, x := range mv {
		if x.NS > 0 {
			continue
		}
		c := m.S
		apply(&c, x)
		l, _ := board(&c.R, c.cap())
		v := l - base + .25*float64(count(c.R)-count(m.S.R)) - .02*float64(g.Cost[m.S.Shop[x.Buy]])
		if c.R.Units > m.S.R.Units && c.R.Units > c.cap()+2 {
			v -= .3
		}
		if v > best {
			best, bi = v, i
		}
	}
	if bi < 0 {
		return Move{}, false
	}
	return mv[bi], true
}
func count(r Roster) int {
	n := 0
	for _, m := range r.M {
		if m != 0 {
			for k := 3; k >= 0; k-- {
				if m>>k&1 == 1 {
					n += k
					break
				}
			}
		}
	}
	return n
}

func evaluate(name string, pol func() Policy, games, workers int) {
	var mu sync.Mutex
	var pl [5]int
	var l, n, lost, buys [ROUNDS + 1]float64
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			p := pol()
			for i := w; i < games; i += workers {
				m := &Match{r: rand.New(rand.NewSource(int64(1e9 + i)))}
				x := m.play(p, func(*State, bool) {})
				mu.Lock()
				pl[x]++
				for r := 1; r <= m.Last; r++ {
					n[r]++
					l[r] += m.Ls[r]
					buys[r] += float64(m.Buys[r])
					if m.Lost[r] == 2 {
						lost[r]++
					}
				}
				mu.Unlock()
			}
		}(w)
	}
	wg.Wait()
	u := 0.
	for i := 1; i < 5; i++ {
		u += utility[i] * 30 * float64(pl[i]) / float64(games)
	}
	fmt.Printf("%s trophies %.2f places", name, u)
	for i := 1; i < 5; i++ {
		fmt.Printf(" %.1f", 100*float64(pl[i])/float64(games))
	}
	fmt.Print("\n   L")
	for r := 1; r < 9; r++ {
		fmt.Printf(" %.2f", l[r]/n[r])
	}
	fmt.Print("\n   loss%")
	for r := 1; r < 9; r++ {
		fmt.Printf(" %.0f", 100*lost[r]/n[r])
	}
	fmt.Print("\n   buys")
	for r := 1; r < 9; r++ {
		fmt.Printf(" %.1f", buys[r]/n[r])
	}
	fmt.Println()
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func names() {
	bounds()
	for i, n := range g.Names {
		switch n {
		case "stab_goblin":
			stab = i
		case "spear_goblin":
			spear = i
		case "dart_goblin":
			dart = i
		case "goblin_machine":
			machine = i
		}
	}
}

func main() {
	if len(os.Args) == 2 && os.Args[1] == "serve" {
		serve(os.Stdin, os.Stdout)
		return
	}
	game := flag.String("game", "runs/planner/game.json", "")
	out := flag.String("out", "runs/planner/net.json", "")
	in := flag.String("in", "", "continue from this network")
	minutes := flag.Float64("minutes", 1, "")
	workers := flag.Int("workers", 12, "")
	lr0 := flag.Float64("lr", .003, "")
	lam := flag.Float64("lambda", .8, "")
	evalN := flag.Int("eval", 20000, "")
	show := flag.Int("show", 0, "print this many games")
	flag.Float64Var(&shiftLo, "shift-lo", shiftLo, "weakest mean rival strength, in standard deviations")
	flag.Float64Var(&shiftHi, "shift-hi", shiftHi, "strongest mean rival strength")
	flag.Float64Var(&tBuy, "buy-seconds", tBuy, "time of one purchase")
	flag.Float64Var(&tSell, "sell-seconds", tSell, "time of one sale")
	look := flag.Int("look", 0, "also play with this many samples per purchase at decision time")
	lookK := flag.Int("look-k", 4, "purchases compared by the lookahead")
	lookMargin := flag.Float64("look-margin", .1, "largest gap to the network's favourite")
	weighN := flag.Int("weigh", 0, "matches whose choices are written to -out with -probe-samples samples each")
	sights := flag.String("sights", "", "lookaheads to play with: samples:purchases:margin:drop:blind:guess:bound, ...")
	smart := flag.Int("smart", 0, "matches of Smart Trade, where every sale pays one more elixir next round")
	mystery := flag.Int("mystery", 0, "matches of the Mystery Shop, where the third card lies face down")
	lookN := flag.Int("look-eval", 2000, "matches of the lookahead")
	probeN := flag.Int("probe", 0, "matches in which the network's choices are checked by playing on")
	probeS := flag.Int("probe-samples", 400, "matches played on per choice")
	probeR := flag.Float64("probe-rate", .05, "share of decisions given to the lookahead")
	dump := flag.String("dump", "", "write states with their values here (parity check)")
	profile := flag.String("cpuprofile", "", "")
	flag.Parse()
	if *profile != "" {
		f, err := os.Create(*profile)
		check(err)
		check(pprof.StartCPUProfile(f))
		defer pprof.StopCPUProfile()
	}
	b, err := os.ReadFile(*game)
	check(err)
	check(json.Unmarshal(b, &g))
	names()
	net := &Net{}
	net.init(rand.New(rand.NewSource(1)))
	if *in != "" {
		b, err := os.ReadFile(*in)
		check(err)
		check(json.Unmarshal(b, net))
	}
	if *minutes > 0 {
		net.widen()
		evaluate("greedy", func() Policy { return greedy }, *evalN, *workers)
	}
	if *minutes > 0 {
		train(net, *minutes, *lr0, *lam, *workers)
	}
	evaluate("net", func() Policy { return fastPolicy(net) }, *evalN, *workers)
	if *probeN > 0 {
		start := time.Now()
		probe(net, *probeN, *probeS, *workers, *probeR, *look, *lookK, *lookMargin)
		fmt.Printf("%.0f s\n", time.Since(start).Seconds())
	} else if *weighN > 0 {
		weigh(net, *weighN, *probeS, *workers, *probeR, *lookMargin, *lookK, *out)
	} else if *sights != "" {
		for _, x := range strings.Split(*sights, ",") {
			var q sight
			_, err := fmt.Sscanf(x, "%d:%d:%f:%f:%f:%d:%d", &q.n, &q.k, &q.margin, &q.drop, &q.blind, &q.guess, &q.bound)
			check(err)
			if q.n == 0 {
				evaluate(x, func() Policy { return boundPolicy(net, q.bound) }, *evalN, *workers)
				continue
			}
			start := time.Now()
			evaluate(x, func() Policy { return fastLook(net, q) }, *lookN, *workers)
			fmt.Printf("   ± %.2f, %.0f s\n", 18/math.Sqrt(float64(*lookN)), time.Since(start).Seconds())
		}
	} else if *smart > 0 {
		smartTrade(net, *smart, *workers)
	} else if *mystery > 0 {
		mysteryShop(net, *mystery, *workers)
	} else if *look > 0 {
		start := time.Now()
		evaluate("look", func() Policy { return lookPolicy(net, *look, *lookK, *lookMargin) }, *lookN, *workers)
		fmt.Printf("%.0f s\n", time.Since(start).Seconds())
	}
	if *minutes > 0 {
		o, err := json.Marshal(net)
		check(err)
		check(os.WriteFile(*out, o, 0o644))
	}
	if *dump != "" {
		type sample struct {
			State
			Stop  bool
			Cap   int
			Value float64
		}
		var rows []sample
		for i := 0; i < 40; i++ {
			m := &Match{r: rand.New(rand.NewSource(int64(500 + i)))}
			m.play(netPolicy(net, 0, nil), func(s *State, stop bool) {
				var f Feat
				features(s, stop, &f)
				if m.r.Intn(8) == 0 {
					rows = append(rows, sample{*s, stop, s.cap(), net.value(&f)})
				}
			})
		}
		o, err := json.Marshal(rows)
		check(err)
		check(os.WriteFile(*dump, o, 0o644))
	}
	for i := 0; i < *show; i++ {
		m := &Match{r: rand.New(rand.NewSource(int64(77 + i)))}
		m.Trace = func(kind string, mv Move, s *State) {
			if kind == "stop" {
				l, bm := board(&s.R, s.cap())
				fmt.Printf("R%d stop elixir %d HP %v L %.1f:", s.Round, s.Elixir, s.HP, l)
				for t := 0; t < NT; t++ {
					for k := 3; k >= 0; k-- {
						if s.R.M[t]>>k&1 == 1 {
							x := ""
							if bm>>t&1 == 1 && s.R.M[t]>>k == 1 {
								x = "*"
							}
							fmt.Printf(" %s%d%s", g.Names[t], k+1, x)
						}
					}
				}
				fmt.Println()
			} else {
				fmt.Printf("  e%d t%.0f buy %s", s.Elixir, s.Time, g.Names[s.Shop[mv.Buy]])
				for i := 0; i < mv.NS; i++ {
					fmt.Printf(" sell %s%d", g.Names[mv.Sell[i][0]], mv.Sell[i][1]+1)
				}
				fmt.Println()
			}
		}
		fmt.Println("place", m.play(netPolicy(net, 0, nil), func(*State, bool) {}))
	}
}
