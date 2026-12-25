package autograd

import (
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/mat"
	"github.com/stretchr/testify/require"
)

// slotEncodeFixture: an observation of 3 leading plain features, then 4
// records of width 5, batch 3, with the given presence per record.
var (
	mixedPresence    = [][]float32{{1, 0, 1}, {0, 0, 1}, {0.7, 1, 0}, {1, 1, 1}} // [slot][batch]
	occupiedPresence = [][]float32{{1, 0.6, 1}, {0.8, 1, 1}, {0.7, 1, 0.9}, {1, 1, 1}}
)

func slotEncodeFixture(rng *rand.Rand, xFlags VarFlag, presence [][]float32) (x, w1, b1, gb, w2, b2 *Var, spec func(SlotPool) SlotEncodeSpec) {
	const lead, width, count, batch, hidden, out = 3, 5, 4, 3, 6, 4
	x = NewVar(lead+width*count, batch, xFlags)
	x.Val.FillRand(rng, -1, 1)
	for s := range count {
		for b := range batch {
			x.Val.Data[(lead+s*width)*batch+b] = presence[s][b]
		}
	}
	w1, b1, gb = randomGradVar(rng, hidden, width), randomGradVar(rng, hidden, 1), randomGradVar(rng, hidden, 1)
	w2, b2 = randomGradVar(rng, out, hidden), randomGradVar(rng, out, 1)
	// Positive biases keep most units off the ReLU kink, so the
	// numerical gradient is well-defined.
	for i := range b1.Val.Data {
		b1.Val.Data[i] += 1
	}
	for i := range b2.Val.Data {
		b2.Val.Data[i] += 1
	}
	return x, w1, b1, gb, w2, b2, func(p SlotPool) SlotEncodeSpec {
		return SlotEncodeSpec{Offset: lead, Width: width, Count: count, Pool: p}
	}
}

// TestSlotEncodeGradient checks every input's gradient numerically. It
// uses occupied records only: an empty record's output is exactly 0,
// which ties for the max and sits on y = presence*h2's kink, so finite
// differences there are meaningless (the composed op chain fails the
// same check). Empty records and ties are covered exactly by
// TestSlotEncodeMatchesComposedOps.
func TestSlotEncodeGradient(t *testing.T) {
	for _, pool := range []SlotPool{SlotPoolConcatenate, SlotPoolSumThenMax} {
		rng := rand.New(rand.NewPCG(21, uint64(pool)))
		x, w1, b1, gb, w2, b2, spec := slotEncodeFixture(rng, FlagRequiresGrad, occupiedPresence)
		out, err := SlotEncode(x, w1, b1, gb, w2, b2, spec(pool))
		require.NoError(t, err)
		gradCheck(t, rng, out, x, w1, b1, gb, w2, b2)
	}
}

// composedSlotEncode is the chain SlotEncode replaces.
func composedSlotEncode(t *testing.T, x, w1, b1, gb, w2, b2 *Var, spec SlotEncodeSpec) *Var {
	t.Helper()
	must := func(v *Var, err error) *Var { require.NoError(t, err); return v }
	records := must(RowSlice(x, spec.Offset, spec.Width*spec.Count))
	folded := must(FoldSlots(records, spec.Count))
	presence := must(RowSlice(folded, 0, 1))
	h := must(ReLU(must(AddBias(must(AddBias(must(MatMul(w1, folded)), b1)), gb))))
	h = must(ReLU(must(AddBias(must(MatMul(w2, h)), b2))))
	h = must(MulBroadcastCols(h, presence))
	if spec.Pool == SlotPoolConcatenate {
		return must(UnfoldSlots(h, spec.Count))
	}
	return must(ConcatRows(must(SumPoolSlots(h, spec.Count)), must(MaxPoolSlots(h, spec.Count))))
}

// TestSlotEncodeMatchesComposedOps: the same outputs and gradients as
// the op chain, with empty records and all-zero max-pool ties - both
// with x constant (the skipped-empty-record path) and with x requiring
// a gradient.
func TestSlotEncodeMatchesComposedOps(t *testing.T) {
	for _, xFlags := range []VarFlag{FlagNone, FlagRequiresGrad} {
		for _, pool := range []SlotPool{SlotPoolConcatenate, SlotPoolSumThenMax} {
			matchComposed(t, xFlags, pool)
		}
	}
}

func matchComposed(t *testing.T, xFlags VarFlag, pool SlotPool) {
	{
		rng := rand.New(rand.NewPCG(5, uint64(pool)))
		x, w1, b1, gb, w2, b2, spec := slotEncodeFixture(rng, xFlags, mixedPresence)
		vars := []*Var{w1, b1, gb, w2, b2}
		if xFlags != FlagNone {
			vars = append(vars, x)
		}
		run := func(build func() *Var) (out []float32, grads [][]float32) {
			for _, p := range vars {
				p.Grad.Clear()
			}
			o := build()
			w := NewVar(o.Val.Rows, o.Val.Cols, FlagNone)
			w.Val.FillRand(rand.New(rand.NewPCG(1, 1)), -1, 1)
			obj, err := Mul(o, w)
			require.NoError(t, err)
			g := BuildGraph(obj)
			g.Forward()
			g.Backward()
			out = append([]float32(nil), o.Val.Data...)
			for _, p := range vars {
				grads = append(grads, append([]float32(nil), p.Grad.Data...))
			}
			return out, grads
		}
		fusedOut, fusedGrads := run(func() *Var {
			v, err := SlotEncode(x, w1, b1, gb, w2, b2, spec(pool))
			require.NoError(t, err)
			return v
		})
		wantOut, wantGrads := run(func() *Var { return composedSlotEncode(t, x, w1, b1, gb, w2, b2, spec(pool)) })
		require.InDeltaSlice(t, wantOut, fusedOut, 1e-5, "x flags %d pool %d output", xFlags, pool)
		for i := range wantGrads {
			require.InDeltaSlice(t, wantGrads[i], fusedGrads[i], 1e-5, "x flags %d pool %d gradient %d", xFlags, pool, i)
		}
	}
}

func TestSlotEncodeRejectsBadShapes(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	x, w1, b1, gb, w2, b2, spec := slotEncodeFixture(rng, FlagNone, mixedPresence)
	s := spec(SlotPoolConcatenate)
	s.Offset = 4 // runs past the last row
	_, err := SlotEncode(x, w1, b1, gb, w2, b2, s)
	require.Error(t, err)
	_, err = SlotEncode(x, w2, b1, gb, w2, b2, spec(SlotPoolConcatenate))
	require.Error(t, err, "w1 width must match the record width")
	_, err = SlotEncode(Constant(mat.New(23, 3)), w1, b1, gb, w2, b2, SlotEncodeSpec{Offset: 3, Width: 5, Count: 4, Pool: 9})
	require.Error(t, err)
}
