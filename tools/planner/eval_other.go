//go:build !amd64

package main

func (n *Net) eval(acc *[H]float32, r *rows) float64 { return n.evalSlow(acc, r) }
func (n *Net) add(acc *[H]float32, r *rows)          { n.addSlow(acc, r) }
func (n *Net) step(d *[H]float32, r *rows)           { n.stepSlow(d, r) }
