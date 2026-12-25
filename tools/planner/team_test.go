package main

import (
	"math"
	"math/rand"
	"testing"
)

// The bounded search finds the best team of all.
func TestBestTeam(t *testing.T) {
	load(t)
	r := rand.New(rand.NewSource(5))
	for i := 0; i < 3000; i++ {
		var m [NT]uint8
		for k := 0; k < 1+r.Intn(11); k++ {
			m[r.Intn(NT)] = uint8(1 + r.Intn(15))
		}
		cap := 1 + r.Intn(7)
		var own []int
		for u, x := range m {
			if x != 0 {
				own = append(own, u)
			}
		}
		want := -1e9
		for mask := 0; mask < 1<<len(own); mask++ {
			var cnt [12]int
			v, n, front := 0., 0, false
			for j, u := range own {
				if mask>>j&1 == 1 {
					n++
					v += g.Unit[u][top(m[u])]
					front = front || g.Front[u]
					for _, x := range g.Traits[u] {
						cnt[x]++
					}
				}
			}
			if n != min(cap, len(own)) {
				continue
			}
			for x, k := range cnt {
				v += g.Trait[x][k]
			}
			if front {
				v += g.FrontBonus
			}
			want = math.Max(want, v)
		}
		if got, _ := board(&Roster{M: m}, cap); math.Abs(got-want) > 1e-9 {
			t.Fatalf("%v cap %d: %v, best %v", m, cap, got, want)
		}
	}
}
