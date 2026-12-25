package main

//go:noescape
func evalAVX(acc, a *float32, idx *int32, w *float32, n int, c *float32) float32

//go:noescape
func addAVX(acc, a *float32, idx *int32, w *float32, n int)

//go:noescape
func stepAVX(a, d *float32, idx *int32, w *float32, n int)
func cpuid(eax, ecx uint32) (a, b, c, d uint32)
func xgetbv() uint32

// AVX2 and FMA, and the system saves the wide registers.
var wide = func() bool {
	if top, _, _, _ := cpuid(0, 0); top < 7 {
		return false
	}
	_, _, c, _ := cpuid(1, 0)
	if c>>12&1 == 0 || c>>27&1 == 0 || xgetbv()&6 != 6 {
		return false
	}
	_, b, _, _ := cpuid(7, 0)
	return b>>5&1 == 1
}()

func (n *Net) eval(acc *[H]float32, r *rows) float64 {
	if wide {
		return float64(n.D + evalAVX(&acc[0], &n.A[0][0], &r.i[0], &r.w[0], r.n, &n.C[0]))
	}
	return n.evalSlow(acc, r)
}
func (n *Net) add(acc *[H]float32, r *rows) {
	if wide {
		addAVX(&acc[0], &n.A[0][0], &r.i[0], &r.w[0], r.n)
		return
	}
	n.addSlow(acc, r)
}

// Moves the rows of an input along d.
func (n *Net) step(d *[H]float32, r *rows) {
	if wide {
		stepAVX(&n.A[0][0], &d[0], &r.i[0], &r.w[0], r.n)
		return
	}
	n.stepSlow(d, r)
}
