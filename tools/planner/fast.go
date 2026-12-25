// The same choices as `Looker`, about fifteen times faster: the hidden layer is kept up to date
// instead of summed anew, team strengths lie in a table keyed by a running hash, and the network is
// evaluated with vector instructions. `go test` compares both.
package main

import (
	"math"
	"math/bits"
	"sort"
	"sync"
	"sync/atomic"
)

// Rows of the input matrix to add to the hidden layer.
type rows struct {
	i [40]int32
	w [40]float32
	n int
}

func (r *rows) put(i int, w float32) { r.i[r.n], r.w[r.n] = int32(i), w; r.n++ }
func (r *rows) ramp(base, n int, x float64) {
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
	r.put(base+i, float32(1-u))
	if u > 0 {
		r.put(base+i+1, float32(u))
	}
}

func (n *Net) evalSlow(acc *[H]float32, r *rows) float64 {
	h := *acc
	n.addSlow(&h, r)
	o := n.D
	for j, x := range h {
		if x > 0 {
			o += x * n.C[j]
		}
	}
	return float64(o)
}
func (n *Net) addSlow(acc *[H]float32, r *rows) {
	for k := 0; k < r.n; k++ {
		a, w := &n.A[r.i[k]], r.w[k]
		for j := range acc {
			acc[j] += w * a[j]
		}
	}
}

func (n *Net) stepSlow(d *[H]float32, r *rows) {
	for k := 0; k < r.n; k++ {
		a, w := &n.A[r.i[k]], r.w[k]
		for j := range d {
			a[j] += w * d[j]
		}
	}
}

// A random number for every unit as the top star of its troop, and for every team size.
var zobrist, zobristCap = func() (z [NT][4]uint64, c [16]uint64) {
	r := &splitmix{0x5eed}
	for t := range z {
		for s := range z[t] {
			z[t][s] = r.Uint64()
		}
	}
	for i := range c {
		c[i] = r.Uint64()
	}
	return
}()

func top(m uint8) int { return bits.Len8(m) - 1 }

// What a purchase does not change during the shopping phase.
type phase struct {
	cap   int      // team size
	room  int      // units on the board and the bench together
	pool  [NT]int8 // copies that no known rival holds
	guess []int    // rounds of the boards that rivals out of sight may have
	open  uint32   // troops the shop can show
	fixed [H]float32
	// Arena rules.
	hidden bool // Mystery Shop: the third card costs three and lies face down
	trade  bool // Trade Training: a two-star unit sells for two more
	train  bool // Merge Training: the first three merges of a round pay one, two and three more
}

func (p *phase) refund(t, s int) int {
	if p.trade && s == 1 {
		return refund(t, s) + 2
	}
	return refund(t, s)
}

// What a purchase changes at once.
type rest struct {
	M       [NT]uint8
	key     uint64
	units   int // with those the bot cannot name
	elixir  int
	charges int
	merged  int // merges of this round
	time    float64
}

type hand struct {
	rest
	mine [NT]int8  // copies we hold
	keep [NT]uint8 // units that cannot be sold
	worn [NT]uint8 // units with an item, which has to come off before the sale
	shop [3]int8
	acc  [H]float32
}

// The strongest team of a roster now and with one more place.
type entry struct {
	key       uint64
	now, next float64
}

type Fast struct {
	net   *Net
	table []entry
	p     phase
	pool  [NT]int8 // copies that no rival holds in this playing out
	rng   splitmix
	s     search
	miss  int // teams searched, states judged and rounds played out, for tests
	vals  int
	plays int
}

const tableBits = 17

func newFast(net *Net) *Fast { return &Fast{net: net, table: make([]entry, 1<<tableBits)} }

func (e *Fast) team(m *[NT]uint8, key uint64) *entry {
	key ^= zobristCap[e.p.cap]
	x := &e.table[key>>(64-tableBits)]
	if x.key != key {
		e.miss++
		e.s.sort(m)
		x.key, x.now = key, e.s.team(e.p.cap)
		x.next = x.now
		if e.p.cap < 6 {
			x.next = e.s.team(e.p.cap + 1)
		}
	}
	return x
}

// Inputs that stay the same until the round ends.
func (e *Fast) begin(s *State, pool *[NT]int8) {
	p := &e.p
	*p = phase{cap: s.cap(), room: s.cap() + BENCH, pool: *pool, hidden: s.Hidden}
	for t := 0; t < NT; t++ {
		if !g.Locked[t] || s.Unlocked>>t&1 == 1 {
			p.open |= 1 << t
		}
	}
	p.fixed = e.net.B
	var r rows
	r.put(fRound+clamp(s.Round, 1, ROUNDS)-1, 1)
	r.put(fHP+clamp(s.HP[0], 0, 10), 1)
	h := [3]int{s.HP[1], s.HP[2], s.HP[3]}
	sort.Sort(sort.Reverse(sort.IntSlice(h[:])))
	for i, x := range h {
		r.put(fRival+i*11+clamp(x, 0, 10), 1)
	}
	r.put(fFast+clamp(s.Fast, 0, 4), 1)
	if s.Extra > 0 {
		r.put(fMisc, float32(s.Extra))
	}
	if s.Steady > 0 {
		r.put(fMisc+1, float32(float64(s.Steady)/5))
	}
	if s.Bonus > 0 {
		r.put(fMisc+3, float32(s.Bonus))
	}
	e.net.add(&p.fixed, &r)
}

// Fills what follows from the units of a hand.
func (e *Fast) settle(h *hand) {
	h.key, h.acc = 0, e.p.fixed
	var r rows
	for t, m := range h.M {
		if m != 0 {
			h.key ^= zobrist[t][top(m)]
		}
		for ; m != 0; m &= m - 1 {
			if r.n == len(r.i) {
				e.net.add(&h.acc, &r)
				r.n = 0
			}
			r.put(fUnits+t*4+bits.TrailingZeros8(m), 1)
		}
	}
	e.net.add(&h.acc, &r)
}

// The value of what is left of a hand; `r` holds the units that differ from h.acc.
func (e *Fast) judge(h *hand, r *rows, x *rest, stop bool) float64 {
	e.vals++
	if stop {
		r.put(fStop, 1)
		for i, t := range h.shop {
			if t >= 0 && !(e.p.hidden && i == 2) {
				r.put(fShop+int(t), 1)
			}
		}
	} else {
		r.ramp(fTime, 10, x.time/5)
	}
	r.put(fElixir+clamp(x.elixir, 0, 23), 1)
	if x.charges > 0 {
		r.put(fMisc+2, float32(float64(x.charges)/10))
	}
	l := e.team(&x.M, x.key)
	r.put(fMisc+4, float32(l.now/10))
	r.ramp(fL, 24, l.now)
	if e.p.cap < 6 {
		r.put(fMisc+5, float32(l.next/10))
	}
	r.ramp(fL+24, 24, l.next)
	r.put(fSpace+clamp(x.units, 0, 12), 1)
	return e.net.eval(&h.acc, r)
}

func (e *Fast) stop(h *hand) float64 {
	var r rows
	if !e.p.hidden {
		return e.judge(h, &r, &h.rest, true)
	}
	// The hidden card counts as the mean of what it can be.
	e.judge(h, &r, &h.rest, true)
	acc := h.acc
	e.net.add(&acc, &r)
	sum, n := 0., 0
	for u := e.unseen(h); u != 0; u &= u - 1 {
		var one rows
		one.put(fShop+bits.TrailingZeros32(u), 1)
		sum += e.net.eval(&acc, &one)
		n++
	}
	return sum / float64(max(n, 1))
}

// Troops that the hidden card can be.
func (e *Fast) unseen(h *hand) uint32 {
	u := e.p.open
	for _, t := range h.shop[:2] {
		if t >= 0 {
			u &^= 1 << t
		}
	}
	return u
}

// A purchase with its sales: units are numbered troop*4+star.
type deal struct {
	slot, n int8
	sell    [2]uint8
}

// Seconds for the sale of unit u.
func (h *hand) sale(u uint8) float64 {
	if h.worn[u>>2]>>(u&3)&1 == 1 {
		return tSell + tItem
	}
	return tSell
}

// What a deal leaves of the hand. The changed rows go to `r`.
func (e *Fast) take(h *hand, d deal, t, cost int, r *rows) rest {
	x := h.rest
	for _, u := range d.sell[:d.n] {
		a, s := int(u>>2), int(u&3)
		x.key ^= zobrist[a][top(x.M[a])]
		x.M[a] &^= 1 << s
		if x.M[a] != 0 {
			x.key ^= zobrist[a][top(x.M[a])]
		}
		x.units--
		x.elixir += e.p.refund(a, s)
		x.time -= h.sale(u)
		r.put(fUnits+int(u), -1)
	}
	m := x.M[t]
	if m != 0 {
		x.key ^= zobrist[t][top(m)]
	}
	s := 0
	for s < 3 && m>>s&1 == 1 {
		m &^= 1 << s
		r.put(fUnits+t*4+s, -1)
		x.units--
		s++
	}
	if m>>s&1 == 0 {
		m |= 1 << s
		r.put(fUnits+t*4+s, 1)
		x.units++
	}
	x.key ^= zobrist[t][top(m)]
	x.M[t] = m
	k := min(s, x.charges)
	x.charges -= k
	x.elixir += s + k - cost
	if e.p.train {
		for i := x.merged + 1; i <= min(3, x.merged+s); i++ {
			x.elixir += i
		}
	}
	x.merged += s
	x.time -= tBuy
	return x
}

func (e *Fast) after(h *hand, d deal, t, cost int) float64 {
	if t < 0 {
		sum, n := 0., 0
		for u := e.unseen(h); u != 0; u &= u - 1 {
			sum += e.after(h, d, bits.TrailingZeros32(u), cost)
			n++
		}
		return sum / float64(max(n, 1))
	}
	var r rows
	x := e.take(h, d, t, cost, &r)
	return e.judge(h, &r, &x, false)
}

func (e *Fast) apply(h *hand, d deal, t, cost int) {
	var r rows
	x := e.take(h, d, t, cost, &r)
	for _, u := range d.sell[:d.n] {
		a := u >> 2
		h.mine[a] = max(0, h.mine[a]-1<<(u&3))
		h.worn[a] &^= 1 << (u & 3)
	}
	h.mine[t]++
	for s := 0; s < 3 && h.M[t]>>s&1 == 1; s++ {
		for _, x := range [2]*[NT]uint8{&h.keep, &h.worn} { // what a unit wears stays on it when it merges
			if x[t]>>s&1 == 1 {
				x[t] = x[t]&^(1<<s) | 1<<(s+1)
			}
		}
	}
	h.rest = x
	e.net.add(&h.acc, &r)
}

// Calls f for every legal purchase, in the order of moves(). A hidden card has troop -1.
func (e *Fast) deals(h *hand, f func(d deal, t, cost int)) {
	if h.time < tBuy {
		return
	}
	var us [4 * NT]uint8
	n := 0
	for t, m := range h.M {
		for m &^= h.keep[t]; m != 0; m &= m - 1 {
			us[n] = uint8(t<<2 | bits.TrailingZeros8(m))
			n++
		}
	}
	for b, x := range h.shop {
		if x < 0 {
			continue
		}
		t := int(x)
		cost := g.Cost[t]
		if e.p.hidden && b == 2 {
			t, cost = -1, hiddenCost
		} else if h.M[t] == 15 {
			continue
		}
		short := cost - h.elixir
		full := h.units >= e.p.room && !(t >= 0 && h.M[t]&1 == 1)
		if short <= 0 && !full {
			f(deal{slot: int8(b)}, t, cost)
			continue
		}
		if h.time < tBuy+tSell {
			continue
		}
		two := h.time > tBuy+2*tSell
		for i := 0; i < n; i++ {
			if int(us[i]>>2) == t {
				continue
			}
			ri, si := e.p.refund(int(us[i]>>2), int(us[i]&3)), h.sale(us[i])
			if h.time < tBuy+si {
				continue
			}
			if short <= ri {
				f(deal{slot: int8(b), n: 1, sell: [2]uint8{us[i]}}, t, cost)
			} else if two {
				for j := i + 1; j < n; j++ {
					if int(us[j]>>2) == t {
						continue
					}
					if rj := e.p.refund(int(us[j]>>2), int(us[j]&3)); short <= ri+rj && rj < short && h.time > tBuy+si+h.sale(us[j]) {
						f(deal{slot: int8(b), n: 2, sell: [2]uint8{us[i], us[j]}}, t, cost)
					}
				}
			}
		}
	}
}

// The network's own choice.
func (e *Fast) best(h *hand) (d deal, t, cost int, ok bool, v float64) {
	v = e.stop(h)
	e.deals(h, func(x deal, xt, xc int) {
		if w := e.after(h, x, xt, xc); w > v {
			d, t, cost, ok, v = x, xt, xc, true, w
		}
	})
	return
}

func (e *Fast) roll(h *hand) {
	var av [NT]int8
	n := 0
	for m := e.p.open; m != 0; m &= m - 1 {
		if t := bits.TrailingZeros32(m); e.pool[t] > h.mine[t] {
			av[n] = int8(t)
			n++
		}
	}
	for i := range h.shop {
		h.shop[i] = -1
		if n > 0 {
			k := intn(&e.rng, n)
			h.shop[i] = av[k]
			av[k] = av[n-1]
			n--
		}
	}
}

// rand.Rand.Intn over the same source.
func intn(r *splitmix, n int) int {
	v := int32(r.Uint64() >> 33)
	if n&(n-1) == 0 {
		return int(v) & (n - 1)
	}
	limit := int32((1 << 31) - 1 - (1<<31)%uint32(n))
	for v > limit {
		v = int32(r.Uint64() >> 33)
	}
	return int(v) % n
}

// Plays on to the end of the shopping phase with the network's choices: the value of the team left.
func (e *Fast) finish(h *hand) float64 {
	e.plays++
	for {
		d, t, cost, ok, v := e.best(h)
		if !ok {
			return v
		}
		if t < 0 {
			t = int(h.shop[2])
		}
		e.apply(h, d, t, cost)
		e.roll(h)
	}
}

// How a decision is looked at: purchases compared, most samples of each, the largest gap to the
// favourite, and by how many standard errors a purchase may fall behind before it is dropped.
type sight struct {
	k, n   int
	margin float64
	drop   float64
	blind  float64 // share of the rivals whose units are not known
	guess  int     // what they count as holding then: 0 random boards of the round, 1 nothing, 2 a wrong board
	bound  int     // what the bot does not sell: 1 fielded units with three stars, 2 units with items; 4: nor plans to
}

// A purchase to look at.
type branch struct {
	d       deal
	t, cost int
	net     float64   // the network's glance
	from    []hand    // after the purchase, one for every troop that a hidden card can be
	v       []float64 // the value of every sample
	mean    float64
}

// Purchases worth a look, best first by the network, and the value of stopping.
func (e *Fast) branches(h *hand, q sight) ([]branch, float64) {
	stop := e.stop(h)
	var o []branch
	best := stop
	e.deals(h, func(d deal, t, cost int) {
		v := e.after(h, d, t, cost)
		o = append(o, branch{d: d, t: t, cost: cost, net: v})
		best = max(best, v)
	})
	sort.SliceStable(o, func(a, b int) bool { return o[a].net > o[b].net })
	n := 0
	for n < len(o) && n < q.k && best-o[n].net <= q.margin {
		n++
	}
	o = o[:n]
	for i := range o {
		b := &o[i]
		can := uint32(0)
		if b.t >= 0 {
			can = 1 << b.t
		} else {
			can = e.unseen(h)
		}
		for ; can != 0; can &= can - 1 {
			c := *h
			e.apply(&c, b.d, bits.TrailingZeros32(can), b.cost)
			b.from = append(b.from, c)
		}
	}
	return o, stop
}

// One way the round can go on after a purchase. Equal numbers bring equal cards.
func (e *Fast) play(b *branch, i int, seed uint64) float64 {
	c := b.from[i%len(b.from)]
	e.rng.s = seed + uint64(i)*0x9E3779B97F4A7C15
	e.pool = e.p.pool
	for _, r := range e.p.guess {
		rows := g.Opp[clamp(r, 1, 8)]
		for _, x := range rows[intn(&e.rng, len(rows))].Held {
			e.pool[x[0]] -= int8(x[1])
		}
	}
	e.roll(&c)
	return e.finish(&c)
}

// Plays every purchase until it has n samples, on one processor for every member of the crew.
func sample(crew []*Fast, o []branch, n int, seed uint64) {
	from := len(o[0].v)
	for i := range o {
		o[i].v = append(o[i].v, make([]float64, n-from)...)
	}
	var next atomic.Int64
	work := func(e *Fast) {
		for {
			j := int(next.Add(1)) - 1
			if j >= (n-from)*len(o) {
				return
			}
			b, k := &o[j%len(o)], from+j/len(o)
			b.v[k] = e.play(b, k, seed)
		}
	}
	if len(crew) == 1 {
		work(crew[0])
	} else {
		var wg sync.WaitGroup
		for _, e := range crew {
			wg.Add(1)
			go func() { defer wg.Done(); work(e) }()
		}
		wg.Wait()
	}
	for i := range o {
		sum := 0.
		for _, x := range o[i].v {
			sum += x
		}
		o[i].mean = sum / float64(n)
	}
}

const batch = 16

// Equal cards make the samples of two purchases alike, so their difference is known much sooner than
// their values. Purchases that are clearly behind the leader get no more samples. Returns the number
// of the best purchase, or -1 to stop, and whether the time was over first.
func race(crew []*Fast, o []branch, stop float64, q sight, seed uint64, late func() bool) (int, bool) {
	quit := branch{mean: stop}
	in := make([]int, len(o)) // still in the race
	for i := range in {
		in[i] = i
	}
	best := -1
	for n := 0; n < q.n && len(in) > 0; {
		if n > 0 && late != nil && late() {
			return best, true
		}
		n = min(n+batch, q.n)
		now := make([]branch, len(in))
		for i, k := range in {
			now[i] = o[k]
		}
		sample(crew, now, n, seed)
		lead := &quit
		best = -1
		for i, k := range in {
			o[k] = now[i]
			if now[i].mean > lead.mean {
				lead, best = &now[i], k
			}
		}
		if q.drop <= 0 {
			continue
		}
		keep := in[:0]
		for i, k := range in {
			if k == best || !behind(&now[i], lead, q.drop) {
				keep = append(keep, k)
			}
		}
		in = keep
		if len(in) == 1 && best >= 0 && behind(&quit, lead, q.drop) {
			break
		}
	}
	return best, false
}

// x is worse than y by more than k standard errors. Stopping has a value without samples.
func behind(x, y *branch, k float64) bool {
	d := y.mean - x.mean
	n := max(len(x.v), len(y.v))
	s := 0.
	for i := 0; i < n; i++ {
		a, b := x.mean, y.mean
		if x.v != nil {
			a = x.v[i]
		}
		if y.v != nil {
			b = y.v[i]
		}
		s += (b - a - d) * (b - a - d)
	}
	return d > 0 && d*d*float64(n)*float64(n-1) > k*k*s
}

func (b *branch) move() Move {
	m := Move{Buy: int(b.d.slot), NS: int(b.d.n)}
	for i := range m.Sell[:m.NS] {
		m.Sell[i] = [2]int{int(b.d.sell[i] >> 2), int(b.d.sell[i] & 3)}
	}
	return m
}

// The hand of a match of the model.
func (e *Fast) hold(m *Match) *hand {
	var pool [NT]int8
	for t := range pool {
		n := capacity(t)
		for i := 1; i < 4; i++ {
			n -= m.Held[i][t]
		}
		pool[t] = int8(max(n, -100))
	}
	s := &m.S
	e.begin(s, &pool)
	h := &hand{rest: rest{M: s.R.M, units: s.R.Units, elixir: s.Elixir, charges: s.MergeCharges, time: s.Time}, shop: s.Shop}
	for t, n := range m.Mine {
		h.mine[t] = int8(n)
	}
	e.settle(h)
	return h
}

// The bot has not looked at some rivals in this round.
func (e *Fast) forget(m *Match, q sight) {
	e.p.guess = e.p.guess[:0]
	for i := 1; i < 4; i++ {
		if x := math.Abs(m.L[i]) * 1000; m.S.HP[i] <= 0 || x-math.Floor(x) >= q.blind {
			continue
		}
		for t := range e.p.pool {
			e.p.pool[t] += int8(m.Held[i][t])
		}
		switch q.guess {
		case 0:
			e.p.guess = append(e.p.guess, m.S.Round)
		case 2:
			rows := g.Opp[clamp(m.S.Round, 1, 8)]
			x := math.Abs(m.L[i]) * 77777
			for _, h := range rows[int((x-math.Floor(x))*float64(len(rows)))].Held {
				e.p.pool[h[0]] -= int8(h[1])
			}
		}
	}
}

// Marks the units of the present team that the bot would not sell.
func (e *Fast) hang(m *Match, h *hand, bound int) {
	var s search
	s.sort(&h.M)
	s.team(e.p.cap)
	worn := 1 + int(m.S.Bonus/.38+.5) // the dagger and the quest items, on the best units
	for i := 0; i < s.n; i++ {
		t, best := s.c[i].t, top(h.M[s.c[i].t])
		if s.mask>>t&1 == 0 {
			continue
		}
		better := 0
		for j := 0; j < s.n; j++ {
			if s.mask>>s.c[j].t&1 == 1 && s.c[j].v > s.c[i].v {
				better++
			}
		}
		if bound&1 != 0 && best >= 2 || bound&2 != 0 && better < worn {
			h.keep[t] |= 1 << best
		}
	}
}

func fastPolicy(net *Net) Policy { return boundPolicy(net, 0) }

func boundPolicy(net *Net, bound int) Policy {
	e := newFast(net)
	return func(m *Match, mv []Move) (Move, bool) {
		if len(mv) == 0 {
			return Move{Buy: -1}, false
		}
		h := e.hold(m)
		if bound&3 != 0 {
			e.hang(m, h, bound)
		}
		d, t, cost, ok, _ := e.best(h)
		if !ok {
			return Move{Buy: -1}, false
		}
		return (&branch{d: d, t: t, cost: cost}).move(), true
	}
}

func fastLook(net *Net, q sight) Policy {
	e := newFast(net)
	return func(m *Match, mv []Move) (Move, bool) {
		if len(mv) == 0 {
			return Move{Buy: -1}, false
		}
		h := e.hold(m)
		if q.blind > 0 {
			e.forget(m, q)
		}
		if q.bound&3 != 0 {
			e.hang(m, h, q.bound)
		}
		o, stop := e.branches(h, q)
		if q.bound&4 == 0 {
			for i := range o {
				for j := range o[i].from {
					o[i].from[j].keep = [NT]uint8{}
				}
			}
		}
		i, _ := race([]*Fast{e}, o, stop, q, m.r.Uint64(), nil)
		if i < 0 {
			return Move{Buy: -1}, false
		}
		return o[i].move(), true
	}
}
