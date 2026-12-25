package main

import (
	"math"
	"testing"
)

func setUp(t *testing.T, change func(*phase), units ...[2]int) (*Fast, *hand) {
	net := load(t)
	e := newFast(net)
	pool := [NT]int8{}
	for i := range pool {
		pool[i] = int8(capacity(i))
	}
	e.begin(&State{Round: 5, HP: [4]int{8, 8, 8, 8}}, &pool)
	change(&e.p)
	h := &hand{rest: rest{elixir: 10, time: 20}, shop: [3]int8{-1, -1, -1}}
	for _, u := range units {
		h.M[u[0]] |= 1 << u[1]
		h.mine[u[0]] += 1 << u[1]
		h.units++
	}
	e.settle(h)
	return e, h
}

// The hidden layer and the hash that purchases keep up to date are those of the hand they leave.
func settled(t *testing.T, e *Fast, h *hand) {
	c := *h
	e.settle(&c)
	if c.key != h.key {
		t.Fatal("hash")
	}
	for i := range c.acc {
		if d := c.acc[i] - h.acc[i]; d > 1e-4 || d < -1e-4 {
			t.Fatalf("hidden unit %d: %v, %v", i, h.acc[i], c.acc[i])
		}
	}
}

const archer, barbarian, knight, pekka = 0, 1, 5, 24

func TestMergeTraining(t *testing.T) {
	for _, train := range []bool{false, true} {
		e, h := setUp(t, func(p *phase) { p.train = train }, [2]int{archer, 0}, [2]int{archer, 1}, [2]int{knight, 0}, [2]int{barbarian, 0})
		e.apply(h, deal{}, archer, 2) // two merges
		want := 10 - 2 + 2
		if train {
			want += 1 + 2
		}
		if h.elixir != want || h.merged != 2 || h.M[archer] != 4 {
			t.Fatalf("%v: elixir %d, want %d, merges %d", train, h.elixir, want, h.merged)
		}
		e.apply(h, deal{}, knight, 2) // the third pays three, the fourth nothing
		e.apply(h, deal{}, barbarian, 2)
		want += 2 * (1 - 2)
		if train {
			want += 3
		}
		if h.elixir != want || h.merged != 4 {
			t.Fatalf("%v: elixir %d, want %d", train, h.elixir, want)
		}
		settled(t, e, h)
	}
}

func TestTradeTraining(t *testing.T) {
	for _, trade := range []bool{false, true} {
		e, h := setUp(t, func(p *phase) { p.trade = trade }, [2]int{archer, 1}, [2]int{knight, 0})
		h.elixir = 0
		e.apply(h, deal{n: 2, sell: [2]uint8{archer<<2 | 1, knight << 2}}, pekka, 3)
		want := 3 + 1 - 3
		if trade {
			want += 2
		}
		if h.elixir != want || h.units != 1 || h.mine[archer] != 0 || h.mine[pekka] != 1 {
			t.Fatalf("%v: elixir %d, want %d; %+v", trade, h.elixir, want, h.rest)
		}
		settled(t, e, h)
	}
}

func TestMergeCharges(t *testing.T) {
	e, h := setUp(t, func(*phase) {}, [2]int{archer, 0}, [2]int{archer, 1})
	h.charges = 1
	e.apply(h, deal{}, archer, 2)
	if h.elixir != 10-2+2+1 || h.charges != 0 {
		t.Fatalf("%+v", h.rest)
	}
}

func TestWornItemsAreNotSold(t *testing.T) {
	e, h := setUp(t, func(*phase) {}, [2]int{archer, 1}, [2]int{knight, 0}, [2]int{barbarian, 0})
	h.elixir, h.shop = 2, [3]int8{pekka, -1, -1}
	h.keep[archer] = 1 << 1
	n := 0
	e.deals(h, func(d deal, _, _ int) {
		n++
		for _, u := range d.sell[:d.n] {
			if u>>2 == archer {
				t.Fatal("sells the unit with the item")
			}
		}
	})
	if n != 2 {
		t.Fatalf("%d purchases", n)
	}
	h.M[archer] |= 1
	h.units++
	e.settle(h)
	e.apply(h, deal{}, archer, 2) // one star, two stars and a new one: three stars wear the item
	if h.M[archer] != 4 || h.keep[archer] != 4 {
		t.Fatalf("units %b, item %b", h.M[archer], h.keep[archer])
	}
}

func TestHiddenCard(t *testing.T) {
	e, h := setUp(t, func(p *phase) { p.hidden = true }, [2]int{archer, 1})
	h.shop = [3]int8{knight, barbarian, pekka}
	var at [3]float64
	e.deals(h, func(d deal, u, cost int) {
		if d.slot == 2 && (u != -1 || cost != hiddenCost) {
			t.Fatalf("the bot sees troop %d for %d", u, cost)
		}
		at[d.slot] = e.after(h, d, u, cost)
	})
	stop := e.stop(h)
	h.shop[2] = archer // whatever lies there, the bot judges it the same
	if v := e.after(h, deal{slot: 2}, -1, hiddenCost); v != at[2] {
		t.Fatalf("%v, then %v", at[2], v)
	}
	if v := e.stop(h); v != stop {
		t.Fatalf("stopping: %v, then %v", stop, v)
	}
	sum, n := 0., 0.
	for u := 0; u < NT; u++ {
		if !g.Locked[u] && u != knight && u != barbarian {
			var r rows
			x := e.take(h, deal{slot: 2}, u, hiddenCost, &r)
			sum += e.judge(h, &r, &x, false)
			n++
		}
	}
	if d := sum/n - at[2]; d > 1e-9 || d < -1e-9 {
		t.Fatalf("%v is not the mean %v", at[2], sum/n)
	}
	o, _ := e.branches(h, sight{k: 9, margin: 1e9})
	for _, b := range o {
		if want := map[bool]int{true: int(n), false: 1}[b.t < 0]; len(b.from) != want {
			t.Fatalf("slot %d goes on from %d hands, want %d", b.d.slot, len(b.from), want)
		}
	}
	for i := 0; i < 200; i++ {
		e.play(&o[i%len(o)], i, 9)
	}
}

// The shop never shows a troop whose copies are all taken, or one that is locked.
func TestRoll(t *testing.T) {
	e, h := setUp(t, func(p *phase) { p.pool[knight] = 2 }, [2]int{knight, 1}, [2]int{archer, 0})
	seen := [NT]int{}
	e.pool = e.p.pool
	for i := 0; i < 5000; i++ {
		e.roll(h)
		a, b, c := h.shop[0], h.shop[1], h.shop[2]
		if a == b || b == c || a == c {
			t.Fatal("equal cards")
		}
		for _, u := range h.shop {
			seen[u]++
		}
	}
	for u, n := range seen {
		if none := u == knight || g.Locked[u]; none != (n == 0) {
			t.Fatalf("%s came %d times", g.Names[u], n)
		}
	}
}

func TestAnItemComesOffBeforeTheSale(t *testing.T) {
	e, h := setUp(t, func(*phase) {}, [2]int{archer, 1}, [2]int{knight, 0})
	h.elixir, h.shop, h.time = 2, [3]int8{pekka, -1, -1}, 10
	h.worn[archer] = 1 << 1
	for _, left := range []float64{10, tBuy + tSell + tItem - .01} {
		h.time = left
		seen := map[uint8]float64{}
		e.deals(h, func(d deal, u, cost int) {
			var r rows
			x := e.take(h, d, u, cost, &r)
			seen[d.sell[0]] = left - x.time
		})
		want := map[uint8]float64{knight << 2: tBuy + tSell, archer<<2 | 1: tBuy + tSell + tItem}
		if left < 10 {
			delete(want, archer<<2|1)
		}
		if len(seen) != len(want) {
			t.Fatalf("%v s left: %v", left, seen)
		}
		for u, s := range want {
			if math.Abs(seen[u]-s) > 1e-9 {
				t.Fatalf("unit %d takes %v s, want %v", u, seen[u], s)
			}
		}
	}
	h.time = 10
	e.apply(h, deal{}, archer, 2) // the new one waits beside two stars
	e.apply(h, deal{}, archer, 2) // and merges with the next: three stars wear the item
	if h.M[archer] != 4 || h.worn[archer] != 4 {
		t.Fatalf("units %b, item %b", h.M[archer], h.worn[archer])
	}
	e.apply(h, deal{n: 1, sell: [2]uint8{archer<<2 | 2}}, pekka, 3)
	if h.worn[archer] != 0 {
		t.Fatal("the item is gone, but the next archer still wears it")
	}
}
