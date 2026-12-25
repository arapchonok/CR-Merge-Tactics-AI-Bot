// How much the network's glance and the played-out rounds say about a purchase: for random decisions
// the network's value, the mean of many samples and their spread, as a table.
package main

import (
	"bufio"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sync"
)

func weigh(net *Net, games, samples, workers int, rate, margin float64, k int, out string) {
	f, err := os.Create(out)
	check(err)
	w := bufio.NewWriter(f)
	fmt.Fprintln(w, "decision,round,option,sales,net,mean,sd,sdpair,mean16,mean64,mean256")
	var mu sync.Mutex
	var wg sync.WaitGroup
	id := 0
	for c := 0; c < workers; c++ {
		wg.Add(1)
		go func(c int) {
			defer wg.Done()
			e := newFast(net)
			pol := fastPolicy(net)
			for i := c; i < games; i += workers {
				m := &Match{r: rand.New(rand.NewSource(int64(6e9 + i)))}
				m.play(func(m *Match, mv []Move) (Move, bool) {
					if len(mv) > 0 && m.r.Float64() < rate {
						o, stop := e.branches(e.hold(m), sight{k: k, margin: margin})
						if len(o) > 0 {
							sample([]*Fast{e}, o, samples, m.r.Uint64())
							mu.Lock()
							fmt.Fprintf(w, "%d,%d,stop,0,%.6f,%.6f,0,%.6f,%.6f,%.6f,%.6f\n", id, m.S.Round, stop, stop, spread(o[0].v, nil), stop, stop, stop)
							for j, b := range o {
								fmt.Fprintf(w, "%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", id, m.S.Round, j, b.d.n, b.net, b.mean, spread(b.v, nil), spread(b.v, o[0].v), mean(b.v[:16]), mean(b.v[:64]), mean(b.v[:256]))
							}
							id++
							mu.Unlock()
						}
					}
					return pol(m, mv)
				}, func(*State, bool) {})
			}
		}(c)
	}
	wg.Wait()
	check(w.Flush())
	check(f.Close())
	fmt.Println(id, "decisions")
}

func mean(v []float64) float64 {
	s := 0.
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// Standard deviation of a sample, or of the differences of two.
func spread(a, b []float64) float64 {
	s, q := 0., 0.
	for i, x := range a {
		if b != nil {
			x -= b[i]
		}
		s += x
		q += x * x
	}
	n := float64(len(a))
	return math.Sqrt(math.Max(0, q/n-s*s/n/n))
}
