// Mystery Shop: the third card costs three elixir and its troop is unknown until it is bought.
package main

import (
	"fmt"
	"math/rand"
	"sync"
	"time"
)

const hiddenCost = 3

type hiddenRule struct {
	name   string
	skip   bool    // never buys the hidden card
	seen   bool    // stopping counts as if every possible hidden card lay open, otherwise as a shop of two
	margin float64 // trophies added to stopping
}

func hiddenPolicy(net *Net, h hiddenRule) Policy {
	l := newLooker(net, 1, 1, 0)
	return func(m *Match, mv []Move) (Move, bool) {
		s := m.S
		var can []int8
		for t := 0; t < NT; t++ {
			if (!g.Locked[t] || s.Unlocked>>t&1 == 1) && int8(t) != s.Shop[0] && int8(t) != s.Shop[1] {
				can = append(can, int8(t))
			}
		}
		mean := func(f func(State) float64) float64 {
			sum := 0.
			for _, t := range can {
				c := s
				c.Shop[2] = t
				sum += f(c)
			}
			return sum / float64(len(can))
		}
		var stop float64
		if h.seen {
			stop = mean(func(c State) float64 { return l.value(&c, true) })
		} else {
			c := s
			c.Shop[2] = -1
			stop = l.value(&c, true)
		}
		best, bi := stop+h.margin/30, -1
		for i, x := range mv {
			if h.skip && x.Buy == 2 {
				continue
			}
			f := func(c State) float64 { apply(&c, x); return l.value(&c, false) }
			v := 0.
			if x.Buy == 2 {
				v = mean(f)
			} else {
				v = f(s)
			}
			if v > best {
				best, bi = v, i
			}
		}
		if bi < 0 {
			return Move{Buy: -1}, false
		}
		return mv[bi], true
	}
}

// Plays equal matches with a policy in an arena and prints the result.
func arena(name string, games, workers int, set func(*State), pol func() Policy) {
	start := time.Now()
	var mu sync.Mutex
	var wg sync.WaitGroup
	var pl [5]int
	var buys, sales, hidden, stops, left float64
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			choose := pol()
			var b, x, hid, n, e float64
			var p [5]int
			for i := w; i < games; i += workers {
				m := &Match{r: rand.New(rand.NewSource(int64(4e9 + i)))}
				set(&m.S)
				p[m.play(func(m *Match, mv []Move) (Move, bool) {
					y, ok := choose(m, mv)
					if ok {
						b++
						x += float64(y.NS)
						if y.Buy == 2 {
							hid++
						}
					} else {
						n++
						e += m.S.Time
					}
					return y, ok
				}, func(*State, bool) {})]++
			}
			mu.Lock()
			buys, sales, hidden, stops, left = buys+b, sales+x, hidden+hid, stops+n, left+e
			for i := range pl {
				pl[i] += p[i]
			}
			mu.Unlock()
		}(w)
	}
	wg.Wait()
	u, n := 0., float64(games)
	for i := 1; i < 5; i++ {
		u += utility[i] * 30 * float64(pl[i]) / n
	}
	fmt.Printf("%-34s trophies %.2f places %.1f %.1f %.1f %.1f, a match: bought %.1f sold %.1f third card %.1f, stopped with %.1f s left, %.0f s\n", name, u,
		100*float64(pl[1])/n, 100*float64(pl[2])/n, 100*float64(pl[3])/n, 100*float64(pl[4])/n, buys/n, sales/n, hidden/n, left/stops, time.Since(start).Seconds())
}

func mysteryShop(net *Net, games, workers int) {
	for _, h := range []hiddenRule{
		{"without the hidden card", true, false, 0},
		{"stopping sees the card", false, true, 0},
		{"stopping sees two cards", false, false, 0},
		{"stopping sees two cards, -0.3", false, false, -.3},
		{"stopping sees two cards, +0.3", false, false, .3},
		{"stopping sees two cards, +0.6", false, false, .6},
	} {
		arena(h.name, games, workers, func(s *State) { s.Hidden = true }, func() Policy { return hiddenPolicy(net, h) })
	}
}

// Smart Trade. The network does not know it: `rule` says what the elixir of the next round is worth.
//
//	-1  nothing
//	0   as much as the same elixir left over at the end of this round, judged by the network
//	x   x trophies each
func smartPolicy(net *Net, rule float64) Policy {
	l := newLooker(net, 1, 1, 0)
	return func(m *Match, mv []Move) (Move, bool) {
		value := func(c State, stop bool) float64 {
			switch {
			case rule < 0 || c.Pending == 0:
				return l.value(&c, stop)
			case rule > 0:
				return l.value(&c, stop) + rule/30*float64(c.Pending)
			case stop:
				c.Elixir += c.Pending
				return l.value(&c, true)
			}
			v := l.value(&c, false)
			c.Shop = [3]int8{-1, -1, -1}
			c.Elixir = 0
			v -= l.value(&c, true)
			c.Elixir = c.Pending
			return v + l.value(&c, true)
		}
		best, bi := value(m.S, true), -1
		for i := range mv {
			c := m.S
			apply(&c, mv[i])
			if v := value(c, false); v > best {
				best, bi = v, i
			}
		}
		if bi < 0 {
			return Move{Buy: -1}, false
		}
		return mv[bi], true
	}
}

func smartTrade(net *Net, games, workers int) {
	set := func(s *State) { s.Smart = true }
	arena("no arena, network", games, workers, func(*State) {}, func() Policy { return smartPolicy(net, -1) })
	arena("the network does not know", games, workers, set, func() Policy { return smartPolicy(net, -1) })
	arena("as elixir left over", games, workers, set, func() Policy { return smartPolicy(net, 0) })
	for _, x := range []float64{.2, .4, .6, .8, 1, 1.3} {
		arena(fmt.Sprintf("%.1f trophies each", x), games, workers, set, func() Policy { return smartPolicy(net, x) })
	}
}
