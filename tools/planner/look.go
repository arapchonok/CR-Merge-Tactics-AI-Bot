// Lookahead at decision time. The network judges a purchase in one glance and its errors are as large
// as the gaps between good purchases. Here every promising purchase is played on to the end of the
// shopping phase many times, and only the final teams are judged by the network.
package main

import (
	"math/rand"
	"sort"
)

type memoKey struct {
	m   [NT]uint8
	cap int8
}
type memo map[memoKey]float64

func (c memo) board(r *Roster, cap int) float64 {
	k := memoKey{r.M, int8(cap)}
	if v, ok := c[k]; ok {
		return v
	}
	v, _ := board(r, cap)
	if len(c) > 400000 {
		clear(c)
	}
	c[k] = v
	return v
}

type Looker struct {
	net    *Net
	n, k   int     // samples per purchase, purchases compared
	margin float64 // purchases further behind the network's favourite are not compared
	memo   memo
	buf    [][]Move
	last   []option // what the last call compared
}
type option struct {
	i    int // index of the move, -1 stops
	v, w float64
}

func newLooker(net *Net, n, k int, margin float64) *Looker {
	return &Looker{net: net, n: n, k: k, margin: margin, memo: memo{}, buf: make([][]Move, 2)}
}

func (l *Looker) value(s *State, stop bool) float64 {
	var f Feat
	featuresWith(s, stop, &f, l.memo.board)
	return l.net.value(&f)
}

// The network's own choice, and the value of stopping.
func (l *Looker) best(s *State, mv []Move) (int, float64) {
	best, bi := l.value(s, true), -1
	for i := range mv {
		c := *s
		apply(&c, mv[i])
		if v := l.value(&c, false); v > best {
			best, bi = v, i
		}
	}
	return bi, best
}

// Finish the shopping phase with the network's choices and return the value of the team left.
func (l *Looker) finish(m *Match) float64 {
	for {
		l.buf[1] = moves(&m.S, l.buf[1])
		i, v := l.best(&m.S, l.buf[1])
		if i < 0 {
			return v
		}
		m.take(l.buf[1][i])
		m.roll()
	}
}

func (l *Looker) choose(m *Match, mv []Move, seed uint64) (Move, bool) {
	o := make([]option, 0, len(mv)+1)
	v := l.value(&m.S, true)
	o = append(o, option{-1, v, v})
	for i := range mv {
		c := m.S
		apply(&c, mv[i])
		v := l.value(&c, false)
		o = append(o, option{i, v, v})
	}
	sort.SliceStable(o, func(a, b int) bool { return o[a].v > o[b].v })
	keep := o[:0:0]
	for i, x := range o {
		if x.i < 0 || i < l.k && o[0].v-x.v <= l.margin {
			keep = append(keep, x)
		}
	}
	if len(keep) > 1 {
		for a := range keep {
			if keep[a].i < 0 {
				continue
			}
			sum := 0.
			for n := 0; n < l.n; n++ {
				c := *m
				c.r = fastRand(seed + uint64(n)*0x9E3779B97F4A7C15)
				c.take(mv[keep[a].i])
				c.roll()
				sum += l.finish(&c)
			}
			keep[a].w = sum / float64(l.n)
		}
	}
	l.last = keep
	b := 0
	for a := range keep {
		if keep[a].w > keep[b].w {
			b = a
		}
	}
	if keep[b].i < 0 {
		return Move{Buy: -1}, false
	}
	return mv[keep[b].i], true
}

func lookPolicy(net *Net, n, k int, margin float64) Policy {
	l := newLooker(net, n, k, margin)
	return func(m *Match, mv []Move) (Move, bool) {
		if len(mv) == 0 {
			return Move{Buy: -1}, false
		}
		return l.choose(m, mv, m.r.Uint64())
	}
}

// splitmix64: a new generator per sample must cost nothing.
type splitmix struct{ s uint64 }

func (x *splitmix) Uint64() uint64 {
	x.s += 0x9E3779B97F4A7C15
	z := x.s
	z = (z ^ z>>30) * 0xBF58476D1CE4E5B9
	z = (z ^ z>>27) * 0x94D049BB133111EB
	return z ^ z>>31
}
func (x *splitmix) Int63() int64      { return int64(x.Uint64() >> 1) }
func (x *splitmix) Seed(seed int64)   { x.s = uint64(seed) }
func fastRand(seed uint64) *rand.Rand { return rand.New(&splitmix{seed}) }

func sortedKeys[V any](m map[string]V) []string {
	k := make([]string, 0, len(m))
	for x := range m {
		k = append(k, x)
	}
	sort.Strings(k)
	return k
}
