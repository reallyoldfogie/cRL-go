package autograd

import (
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/mat"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func randomGradVar(rng *rand.Rand, rows, cols int) *Var {
	v := NewVar(rows, cols, FlagRequiresGrad)
	v.Val.FillRand(rng, -1, 1)
	return v
}

// weightedSum makes the gradcheck objective sensitive to *where* each
// output element lands (a plain sum is invariant to permutations, so it
// can't catch an index bug in a reshape op).
func weightedSum(t *testing.T, rng *rand.Rand, out *Var) *Var {
	t.Helper()
	w := NewVar(out.Val.Rows, out.Val.Cols, FlagNone)
	w.Val.FillRand(rng, -1, 1)
	prod, err := Mul(out, w)
	require.NoError(t, err)
	return prod
}

func gradCheck(t *testing.T, rng *rand.Rand, out *Var, inputs ...*Var) {
	t.Helper()
	objective := weightedSum(t, rng, out)
	graph := BuildGraph(objective)
	graph.Forward()
	graph.Backward()
	for _, in := range inputs {
		assertMatricesClose(t, in.Grad, numericalGradient(in, objective, graph.Forward), gradCheckTolerance)
	}
}

func TestRowSliceForwardAndGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	x := randomGradVar(rng, 5, 3)
	out, err := RowSlice(x, 1, 3)
	require.NoError(t, err)
	BuildGraph(out).Forward()
	assert.Equal(t, x.Val.Data[3:12], out.Val.Data)
	gradCheck(t, rng, out, x)

	_, err = RowSlice(x, 3, 3)
	assert.Error(t, err, "slice past the last row")
}

func TestConcatRowsForwardAndGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	a, b := randomGradVar(rng, 2, 3), randomGradVar(rng, 4, 3)
	out, err := ConcatRows(a, b)
	require.NoError(t, err)
	BuildGraph(out).Forward()
	assert.Equal(t, append(append([]float32{}, a.Val.Data...), b.Val.Data...), out.Val.Data)
	gradCheck(t, rng, out, a, b)

	_, err = ConcatRows(a, randomGradVar(rng, 2, 2))
	assert.Error(t, err, "column counts differ")
}

// TestFoldSlotsLayout pins the documented index mapping
// out[w, b*numSlots+s] = in[s*W+w, b] on a hand-built block.
func TestFoldSlotsLayout(t *testing.T) {
	// 3 slots of width 2, batch 2: in[s*2+w, b] = 100*b + 10*s + w.
	in := mat.New(6, 2)
	for s := 0; s < 3; s++ {
		for w := 0; w < 2; w++ {
			for b := 0; b < 2; b++ {
				in.Data[(s*2+w)*2+b] = float32(100*b + 10*s + w)
			}
		}
	}
	x := Constant(in)
	folded, err := FoldSlots(x, 3)
	require.NoError(t, err)
	BuildGraph(folded).Forward()
	require.Equal(t, 2, folded.Val.Rows)
	require.Equal(t, 6, folded.Val.Cols)
	for w := 0; w < 2; w++ {
		for b := 0; b < 2; b++ {
			for s := 0; s < 3; s++ {
				assert.Equal(t, float32(100*b+10*s+w), folded.Val.Data[w*6+b*3+s])
			}
		}
	}

	unfolded, err := UnfoldSlots(folded, 3)
	require.NoError(t, err)
	BuildGraph(unfolded).Forward()
	assert.Equal(t, in.Data, unfolded.Val.Data, "UnfoldSlots must invert FoldSlots exactly")
}

func TestFoldAndUnfoldSlotsGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	x := randomGradVar(rng, 4*3, 2)
	folded, err := FoldSlots(x, 4)
	require.NoError(t, err)
	gradCheck(t, rng, folded, x)

	y := randomGradVar(rng, 3, 2*4)
	unfolded, err := UnfoldSlots(y, 4)
	require.NoError(t, err)
	gradCheck(t, rng, unfolded, y)
}

func TestPoolSlotsForwardAndGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	// E=2, B=2, 3 slots: columns b*3+s.
	x := &Var{Flags: FlagRequiresGrad, Val: &mat.Matrix{Rows: 2, Cols: 6, Data: []float32{
		1, 5, 2, 0, -1, 3,
		4, 4, 1, 2, 7, 6,
	}}, Grad: mat.New(2, 6)}

	sum, err := SumPoolSlots(x, 3)
	require.NoError(t, err)
	BuildGraph(sum).Forward()
	assert.Equal(t, []float32{8, 2, 9, 15}, sum.Val.Data)

	max, err := MaxPoolSlots(x, 3)
	require.NoError(t, err)
	BuildGraph(max).Forward()
	assert.Equal(t, []float32{5, 3, 4, 7}, max.Val.Data, "ties take the first slot")

	r := randomGradVar(rng, 3, 4*5)
	sumR, err := SumPoolSlots(r, 5)
	require.NoError(t, err)
	gradCheck(t, rng, sumR, r)

	// Max's finite difference is only meaningful away from ties: space
	// every value at least 0.1 apart (5x the perturbation range), shuffled.
	r2 := NewVar(3, 4*5, FlagRequiresGrad)
	for i, p := range rng.Perm(len(r2.Val.Data)) {
		r2.Val.Data[i] = float32(p)*0.1 - 3
	}
	maxR, err := MaxPoolSlots(r2, 5)
	require.NoError(t, err)
	gradCheck(t, rng, maxR, r2)
}

// TestSharedSlotEncoderGradient composes the ops the way a shared slot
// encoder does - fold, one weight matrix for every slot, presence mask,
// sum+max pool, concat - and gradchecks the shared weights end to end.
func TestSharedSlotEncoderGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	const slots, width, enc, batch = 4, 3, 2, 3
	block := NewVar(slots*width, batch, FlagNone)
	block.Val.FillRand(rng, -1, 1)
	// Row 0 of each record is presence: mark slot 2 empty everywhere.
	for b := 0; b < batch; b++ {
		for s := 0; s < slots; s++ {
			presence := float32(1)
			if s == 2 {
				presence = 0
			}
			block.Val.Data[(s*width)*batch+b] = presence
		}
	}
	w := randomGradVar(rng, enc, width)
	bias := randomGradVar(rng, enc, 1)

	folded, err := FoldSlots(block, slots)
	require.NoError(t, err)
	presence, err := RowSlice(folded, 0, 1)
	require.NoError(t, err)
	hidden, err := MatMul(w, folded)
	require.NoError(t, err)
	hidden, err = AddBias(hidden, bias)
	require.NoError(t, err)
	hidden, err = Tanh(hidden) // smooth, so the finite difference is reliable
	require.NoError(t, err)
	masked, err := MulBroadcastCols(hidden, presence)
	require.NoError(t, err)
	sum, err := SumPoolSlots(masked, slots)
	require.NoError(t, err)
	max, err := MaxPoolSlots(masked, slots)
	require.NoError(t, err)
	out, err := ConcatRows(sum, max)
	require.NoError(t, err)

	gradCheck(t, rng, out, w, bias)
}
