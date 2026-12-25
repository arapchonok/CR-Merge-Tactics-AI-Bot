// Is the network's choice right? Both choices are played to the end of the match many times.
package main

import (
	"fmt"
	"math"
	"math/rand"
	"sync"
)

// Trophies of a choice: the match goes on with the policy after it. Equal seeds for equal samples.
func (m *Match) worth(mv Move, pol Policy, n int, seed uint64, out []float64) {
	for i := 0; i < n; i++ {
		c := *m
		c.buf, c.Trace = nil, nil
		c.r = fastRand(seed + uint64(i)*0x9E3779B97F4A7C15)
		if mv.Buy >= 0 {
			c.take(mv)
			c.roll()
		}
		out[i] = 30 * utility[c.resume(pol, mv.Buy < 0)]
	}
}

type probeSum struct{ n, chance, d, v, dd, gap float64 }

func (p *probeSum) add(d, v, gap float64) { p.n++; p.d += d; p.v += v; p.dd += d * d; p.gap += gap }

// Purchases that complete three or four stars without a sale.
func completes(s *State, mv Move) bool {
	t := int(s.Shop[mv.Buy])
	return mv.NS == 0 && s.R.M[t]&3 == 3
}

// Classes of how far the network puts the purchase behind its favourite, in trophies.
var gaps = []float64{.15, .3, .5, .75, 1, 1.5, 2}

func class(gap float64) int {
	i := 0
	for i < len(gaps) && gap >= gaps[i] {
		i++
	}
	return i
}

// The network's best way to complete three or four stars that needs a sale, when it prefers something else.
func (l *Looker) bySales(m *Match, mv []Move, own Move) (Move, bool) {
	best, bi := 0., -1
	for i, x := range mv {
		if m.S.R.M[m.S.Shop[x.Buy]]&3 != 3 {
			continue
		}
		if x == own || x.NS == 0 {
			return own, false
		}
		c := m.S
		apply(&c, x)
		if v := l.value(&c, false); bi < 0 || v > best {
			best, bi = v, i
		}
	}
	if bi < 0 {
		return own, false
	}
	return mv[bi], true
}

func probe(net *Net, games, samples, workers int, rate float64, look, lookK int, margin float64) {
	var mu sync.Mutex
	sums := map[string]*probeSum{}
	put := func(k string, d, v, gap float64) {
		if sums[k] == nil {
			sums[k] = &probeSum{}
		}
		sums[k].add(d, v, gap)
	}
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			l := newLooker(net, max(look, 1), lookK, margin)
			roll := func(m *Match, mv []Move) (Move, bool) {
				if i, _ := l.best(&m.S, mv); i >= 0 {
					return mv[i], true
				}
				return Move{Buy: -1}, false
			}
			a, b := make([]float64, samples), make([]float64, samples)
			pick := rand.New(rand.NewSource(int64(w + 1)))
			compare := func(m *Match, x, y Move) (float64, float64) {
				seed := pick.Uint64()
				m.worth(x, roll, samples, seed, a)
				m.worth(y, roll, samples, seed, b)
				d, dd := 0., 0.
				for i := range a {
					d += a[i] - b[i]
					dd += (a[i] - b[i]) * (a[i] - b[i])
				}
				n := float64(samples)
				d /= n
				return d, (dd/n - d*d) / n
			}
			for i := w; i < games; i += workers {
				m := &Match{r: rand.New(rand.NewSource(int64(3e9 + i)))}
				m.play(func(m *Match, mv []Move) (Move, bool) {
					i, v := l.best(&m.S, mv)
					own := Move{Buy: -1}
					if i >= 0 {
						own = mv[i]
					}
					if len(mv) > 0 {
						if x, ok := l.bySales(m, mv, own); ok {
							c := m.S
							apply(&c, x)
							d, e := compare(m, x, own)
							kind := "3-4 stars paid by sales instead of another card"
							if own.Buy < 0 {
								kind = "3-4 stars paid by sales instead of stopping"
							}
							gap := 30 * (v - l.value(&c, false))
							mu.Lock()
							put(kind, d, e, gap)
							put(fmt.Sprintf("3-4 stars paid by sales, network gap class %d", class(gap)), d, e, gap)
							mu.Unlock()
						}
						for _, x := range mv {
							if !completes(&m.S, x) {
								continue
							}
							mu.Lock()
							put("chances of 3-4 stars", 0, 0, 0)
							mu.Unlock()
							if x == own {
								break
							}
							c := m.S
							apply(&c, x)
							d, e := compare(m, x, own)
							kind := "3-4 stars instead of another card"
							if own.Buy < 0 {
								kind = "3-4 stars instead of stopping"
							} else if own.NS > 0 {
								kind = "3-4 stars instead of a card with sales"
							}
							gap := 30 * (v - l.value(&c, false))
							mu.Lock()
							put(kind, d, e, gap)
							put(fmt.Sprintf("%s, round %d", kind, m.S.Round), d, e, gap)
							put(fmt.Sprintf("3-4 stars, network gap class %d", class(gap)), d, e, gap)
							mu.Unlock()
							break
						}
						if look > 0 && pick.Float64() < rate {
							y, ok := l.choose(m, mv, pick.Uint64())
							if !ok {
								y = Move{Buy: -1}
							}
							mu.Lock()
							put("decisions looked ahead", 0, 0, 0)
							mu.Unlock()
							if y != own {
								d, e := compare(m, y, own)
								mu.Lock()
								put("lookahead instead of the network", d, e, 0)
								put(fmt.Sprintf("lookahead instead of the network, round %d", m.S.Round), d, e, 0)
								mu.Unlock()
							}
						}
					}
					return own, own.Buy >= 0
				}, func(*State, bool) {})
			}
		}(w)
	}
	wg.Wait()
	for _, k := range sortedKeys(sums) {
		p := sums[k]
		if p.v == 0 {
			fmt.Printf("%-55s %.3f per match\n", k, p.n/float64(games))
			continue
		}
		fmt.Printf("%-55s %.3f per match, gain %+.2f ± %.2f trophies each, spread of true gains %.2f, the network saw %+.2f\n", k, p.n/float64(games), p.d/p.n,
			math.Sqrt(p.dd/p.n-p.d*p.d/p.n/p.n)/math.Sqrt(p.n), math.Sqrt(math.Max(0, p.dd/p.n-p.d*p.d/p.n/p.n-p.v/p.n)), -p.gap/p.n)
	}
}
