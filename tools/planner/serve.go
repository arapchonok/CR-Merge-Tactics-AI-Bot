// Plays purchases on for the bot (mt_lookahead.py): one JSON line asks, one line answers.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"time"
)

// What a purchase leaves. M: bit s of a troop is a unit with s+1 stars; Keep: units that cannot be sold;
// Worn: units with an item.
type leaves struct {
	M, Mine         []int
	Keep, Worn      []int
	Units, Elixir   int
	Charges, Merged int
	Time            float64
}

type question struct {
	Round, HP, Fast, Extra, Steady int
	Rivals                         [3]int
	Bonus                          float64
	Cap, Room                      int
	Rule                           string // the arena
	Pool                           []int  // copies that no rival holds
	Open                           []int  // troops the shop can show
	Stop                           float64
	Options                        [][]leaves // a hidden card has one for every troop it can be
	Samples                        int
	Drop, Seconds                  float64
	Seed                           uint64
}

type reply struct {
	Best    int       `json:"best"` // -1: stop
	Values  []float64 `json:"values"`
	Net     []float64 `json:"net"`
	Samples []int     `json:"samples"`
	Late    bool      `json:"late"` // the time was over before the samples were
	Seconds float64   `json:"seconds"`
}

func (e *Fast) ask(q *question) []branch {
	var pool [NT]int8
	for t, n := range q.Pool {
		pool[t] = int8(clamp(n, -100, 100))
	}
	s := State{Round: q.Round, HP: [4]int{q.HP, q.Rivals[0], q.Rivals[1], q.Rivals[2]}, Fast: q.Fast, Extra: q.Extra, Steady: q.Steady, Bonus: q.Bonus}
	e.begin(&s, &pool)
	p := &e.p
	p.cap, p.room, p.open = q.Cap, q.Room, 0
	for _, t := range q.Open {
		p.open |= 1 << t
	}
	p.hidden, p.trade, p.train = q.Rule == "mystery_shop", q.Rule == "trade_training", q.Rule == "merge_training"
	o := make([]branch, len(q.Options))
	for i, x := range q.Options {
		for _, a := range x {
			h := hand{rest: rest{units: a.Units, elixir: a.Elixir, charges: a.Charges, merged: a.Merged, time: a.Time}, shop: [3]int8{-1, -1, -1}}
			for t := range h.M {
				h.M[t], h.mine[t], h.keep[t], h.worn[t] = uint8(a.M[t]), int8(a.Mine[t]), uint8(a.Keep[t]), uint8(a.Worn[t])
			}
			e.settle(&h)
			var r rows
			o[i].net += e.judge(&h, &r, &h.rest, false) / float64(len(x))
			o[i].from = append(o[i].from, h)
		}
	}
	return o
}

func serve(in io.Reader, out io.Writer) {
	d := json.NewDecoder(bufio.NewReaderSize(in, 1<<20))
	w := json.NewEncoder(out)
	var start struct {
		Game            json.RawMessage
		Net             *Net
		Threads         int
		Buy, Sell, Item float64
	}
	check(d.Decode(&start))
	check(json.Unmarshal(start.Game, &g))
	names()
	tBuy, tSell, tItem = start.Buy, start.Sell, start.Item
	crew := make([]*Fast, start.Threads)
	for i := range crew {
		crew[i] = newFast(start.Net)
	}
	check(w.Encode(map[string]bool{"ready": true, "wide": wide}))
	for {
		var q question
		if err := d.Decode(&q); err == io.EOF {
			return
		} else if err != nil {
			w.Encode(map[string]string{"error": err.Error()})
			return
		}
		if err := w.Encode(answer(crew, &q)); err != nil {
			return
		}
	}
}

func answer(crew []*Fast, q *question) (a any) {
	defer func() {
		if r := recover(); r != nil {
			a = map[string]string{"error": fmt.Sprint(r)}
		}
	}()
	begin := time.Now()
	o := crew[0].ask(q)
	for _, e := range crew[1:] {
		e.p = crew[0].p
	}
	late := func() bool { return time.Since(begin).Seconds() > q.Seconds }
	var r reply
	r.Best, r.Late = race(crew, o, q.Stop, sight{n: q.Samples, drop: q.Drop}, q.Seed, late)
	for _, b := range o {
		r.Values, r.Net, r.Samples = append(r.Values, b.mean), append(r.Net, b.net), append(r.Samples, len(b.v))
	}
	r.Seconds = time.Since(begin).Seconds()
	return r
}
