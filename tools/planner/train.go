// The network learns from matches that it plays itself: TD(λ) over the hands that purchases leave.
package main

import (
	"fmt"
	"math/rand"
	"sync"
	"sync/atomic"
	"time"
)

type step struct {
	x    rows
	v    float64
	expl bool
}

func (f *Feat) rows(r *rows) {
	r.n = f.N
	for k := 0; k < f.N; k++ {
		r.i[k], r.w[k] = int32(f.I[k]), f.V[k]
	}
}

func (n *Net) learn(x *rows, target, lr float64) float64 {
	h := n.B
	n.add(&h, x)
	o := n.D
	for j, v := range h {
		if v > 0 {
			o += v * n.C[j]
		}
	}
	e := target - float64(o)
	st := float32(lr * e)
	var d [H]float32
	for j, v := range h {
		if v > 0 {
			d[j] = st * n.C[j]
			n.C[j] += st * v
			n.B[j] += d[j]
		}
	}
	n.D += st
	n.step(&d, x)
	return e * e
}

// A narrower network that was read into this one goes on as the same function with more units.
func (n *Net) widen() {
	k := H
	for k > 1 && n.C[k-1] == 0 && n.B[k-1] == 0 {
		k--
	}
	if k > H/2 {
		return
	}
	r := rand.New(rand.NewSource(3))
	for j := H - 1; j >= 0; j-- {
		c := 0
		for i := j % k; i < H; i += k {
			c++
		}
		n.B[j] = n.B[j%k]
		n.C[j] = n.C[j%k] / float32(c)
		for i := range n.A {
			n.A[i][j] = n.A[i][j%k] + float32(r.NormFloat64()*.01)
		}
	}
	fmt.Println("widened from", k, "to", H)
}

// Exploration and the size of the steps shrink to the end; the result is the mean of the last networks.
func train(net *Net, minutes, lr0, lambda float64, workers int) {
	start := time.Now()
	total := time.Duration(minutes * float64(time.Minute))
	var games, errs int64
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			r := rand.New(rand.NewSource(time.Now().UnixNano() + int64(w)*7919))
			steps := make([]step, 0, 256)
			own := fastPolicy(net)
			var f Feat
			for {
				frac := float64(time.Since(start)) / float64(total)
				if frac >= 1 {
					return
				}
				lr := lr0 * (1 - .95*frac)
				eps := .06 * (1 - frac)
				var expl bool
				steps = steps[:0]
				m := &Match{r: r}
				place := m.play(func(m *Match, mv []Move) (Move, bool) {
					if expl = len(mv) > 0 && r.Float64() < eps; expl {
						return mv[r.Intn(len(mv))], true
					}
					return own(m, mv)
				}, func(s *State, stop bool) {
					steps = append(steps, step{expl: expl})
					x := &steps[len(steps)-1]
					features(s, stop, &f)
					f.rows(&x.x)
					b := net.B
					x.v = net.eval(&b, &x.x)
				})
				G := utility[place]
				e := 0.
				for i := len(steps) - 1; i >= 0; i-- {
					e += net.learn(&steps[i].x, G, lr)
					if steps[i].expl { // do not credit a random move to what came before it
						G = steps[i].v
					} else {
						G = (1-lambda)*steps[i].v + lambda*G
					}
				}
				atomic.AddInt64(&errs, int64(1e6*e/float64(len(steps))))
				if k := atomic.AddInt64(&games, 1); k%500000 == 0 {
					fmt.Printf("%d games %.0fs mse %.4f\n", k, time.Since(start).Seconds(), float64(atomic.SwapInt64(&errs, 0))/1e6/500000)
				}
			}
		}(w)
	}
	time.Sleep(total * 2 / 3)
	sum, n := make([]float64, NIN*H+2*H+1), 0.
	for time.Since(start) < total {
		n++
		net.each(func(i int, x *float32) { sum[i] += float64(*x) })
		time.Sleep(50 * time.Millisecond)
	}
	wg.Wait()
	fmt.Println(games, "games")
	evaluate("last", func() Policy { return fastPolicy(net) }, 60000, workers)
	net.each(func(i int, x *float32) { *x = float32(sum[i] / n) })
}

func (n *Net) each(f func(i int, x *float32)) {
	k := 0
	for i := range n.A {
		for j := range n.A[i] {
			f(k, &n.A[i][j])
			k++
		}
	}
	for j := range n.B {
		f(k, &n.B[j])
		f(k+1, &n.C[j])
		k += 2
	}
	f(k, &n.D)
}
