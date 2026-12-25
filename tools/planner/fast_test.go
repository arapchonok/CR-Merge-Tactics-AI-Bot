package main

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"testing"
)

func load(t testing.TB) *Net {
	b, err := os.ReadFile("../../runs/planner/tempo3/game.json")
	if err != nil {
		t.Skip(err)
	}
	check(json.Unmarshal(b, &g))
	names()
	b, err = os.ReadFile("../../runs/planner/tempo3/net7.json")
	if err != nil {
		t.Skip(err)
	}
	net := &Net{}
	check(json.Unmarshal(b, net))
	return net
}

// Every state of some matches: the same purchases, values and samples as the plain version.
func TestFastIsTheSame(t *testing.T) {
	net := load(t)
	for _, simd := range []bool{true, false} {
		if simd && !wide {
			continue
		}
		was := wide
		wide = simd
		e, l := newFast(net), newLooker(net, 1, 1, 0)
		pol := netPolicy(net, 0, nil)
		n, worst := 0, 0.
		same := func(a, b float64, what string) {
			d := math.Abs(a - b)
			worst = math.Max(worst, d)
			if d > 2e-5 {
				t.Fatalf("%s: %v against %v", what, a, b)
			}
		}
		for i := 0; i < 60; i++ {
			m := &Match{r: rand.New(rand.NewSource(int64(7e8 + i)))}
			m.play(func(m *Match, mv []Move) (Move, bool) {
				if len(mv) == 0 {
					return pol(m, mv)
				}
				h := e.hold(m)
				same(e.stop(h), l.value(&m.S, true), "stop")
				k := 0
				e.deals(h, func(d deal, u, cost int) {
					b := branch{d: d, t: u, cost: cost}
					if k >= len(mv) || b.move() != mv[k] {
						t.Fatalf("purchase %d: %+v against %+v", k, b.move(), mv[k])
					}
					c := m.S
					apply(&c, mv[k])
					same(e.after(h, d, u, cost), l.value(&c, false), "purchase")
					k++
				})
				if k != len(mv) {
					t.Fatalf("%d purchases against %d", k, len(mv))
				}
				if n++; n%23 == 0 {
					o, _ := e.branches(h, sight{k: 1000, margin: 1e9})
					b := &o[m.r.Intn(len(o))]
					c := *m
					c.buf, c.Trace = nil, nil
					seed := m.r.Uint64()
					c.r = fastRand(seed)
					c.take(b.move())
					c.roll()
					same(e.play(b, 0, seed), l.finish(&c), "sample")
				}
				return pol(m, mv)
			}, func(*State, bool) {})
		}
		t.Logf("wide %v: %d states, largest difference %.1e, %d teams searched", simd, n, worst, e.miss)
		wide = was
	}
}

// The same purchase whatever the number of processors, and early drops hardly ever change it.
func TestRace(t *testing.T) {
	net := load(t)
	crew := []*Fast{newFast(net), newFast(net), newFast(net)}
	pol := netPolicy(net, 0, nil)
	n, other := 0, 0
	loss := 0.
	for i := 0; i < 6; i++ {
		m := &Match{r: rand.New(rand.NewSource(int64(7e8 + i)))}
		m.play(func(m *Match, mv []Move) (Move, bool) {
			if len(mv) > 1 && m.r.Intn(4) == 0 {
				h := crew[0].hold(m)
				for _, e := range crew[1:] {
					e.p = crew[0].p
				}
				q := sight{k: 6, n: 96, margin: .1}
				o, stop := crew[0].branches(h, q)
				all, _ := race(crew, o, stop, q, 5, nil)
				p, _ := crew[0].branches(h, q)
				if one, _ := race(crew[:1], p, stop, q, 5, nil); one != all {
					t.Fatalf("one processor: %d, three: %d", one, all)
				}
				q.drop = 2.5
				p, _ = crew[0].branches(h, q)
				n++
				if early, _ := race(crew, p, stop, q, 5, nil); early != all {
					other++
					v := func(i int) float64 {
						if i < 0 {
							return stop
						}
						return o[i].mean
					}
					loss += v(all) - v(early)
				}
			}
			return pol(m, mv)
		}, func(*State, bool) {})
	}
	t.Logf("%d decisions, %d other choices after early drops, %.4f lost by them", n, other, loss)
	if other*10 > n {
		t.Fatal("too many")
	}
}
