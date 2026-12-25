package autograd

import "fmt"

// This file holds the shape-manipulation and pooling ops a shared
// per-slot encoder needs (actorcritic's slot encoder, e.g. one learned
// encoder applied to every inventory slot of an observation). Matrices
// follow this package's convention: features are rows, batch members are
// columns, data is row-major.
//
// A "slot block" is numSlots consecutive records of width W stacked in
// one observation column: rows s*W .. s*W+W-1 hold slot s. FoldSlots
// turns that into one column per (batch member, slot) pair, so a single
// MatMul applies the same weights to every slot; PoolSlots and
// UnfoldSlots turn the per-slot results back into per-batch-member
// columns.

// rowSliceOp selects rows [start, start+n) of its input.
type rowSliceOp struct{ start, n int }

func (rowSliceOp) NumInputs() int { return 1 }

func (o rowSliceOp) Shape(inputs ...*Var) (int, int, bool) {
	in := inputs[0]
	if in == nil || o.start < 0 || o.n <= 0 || o.start+o.n > in.Val.Rows {
		return 0, 0, false
	}
	return o.n, in.Val.Cols, true
}

func (o rowSliceOp) Forward(v *Var) {
	in := v.Inputs[0].Val
	cols := in.Cols
	copy(v.Val.Data, in.Data[o.start*cols:(o.start+o.n)*cols])
}

func (o rowSliceOp) Backward(v *Var) {
	in := v.Inputs[0]
	if !requiresGrad(in) {
		return
	}
	cols := in.Val.Cols
	dst := in.Grad.Data[o.start*cols : (o.start+o.n)*cols]
	for i, g := range v.Grad.Data {
		dst[i] += g
	}
}

// RowSlice returns rows [start, start+n) of in.
func RowSlice(in *Var, start, n int) (*Var, error) {
	return newNode(rowSliceOp{start: start, n: n}, in)
}

// concatRowsOp stacks its inputs (all with the same column count)
// vertically, in order.
type concatRowsOp struct{ n int }

func (o concatRowsOp) NumInputs() int { return o.n }

func (concatRowsOp) Shape(inputs ...*Var) (int, int, bool) {
	if len(inputs) == 0 || inputs[0] == nil {
		return 0, 0, false
	}
	cols := inputs[0].Val.Cols
	rows := 0
	for _, in := range inputs {
		if in == nil || in.Val.Cols != cols {
			return 0, 0, false
		}
		rows += in.Val.Rows
	}
	return rows, cols, true
}

func (concatRowsOp) Forward(v *Var) {
	offset := 0
	for _, in := range v.Inputs {
		offset += copy(v.Val.Data[offset:], in.Val.Data)
	}
}

func (concatRowsOp) Backward(v *Var) {
	offset := 0
	for _, in := range v.Inputs {
		size := len(in.Val.Data)
		if requiresGrad(in) {
			for i, g := range v.Grad.Data[offset : offset+size] {
				in.Grad.Data[i] += g
			}
		}
		offset += size
	}
}

// ConcatRows stacks inputs vertically. Every input must have the same
// column count.
func ConcatRows(inputs ...*Var) (*Var, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("autograd: ConcatRows needs at least one input")
	}
	return newNode(concatRowsOp{n: len(inputs)}, inputs...)
}

// foldSlotsOp reshapes a (numSlots*W, B) slot block into (W, B*numSlots):
// out[w, b*numSlots+s] = in[s*W+w, b].
type foldSlotsOp struct{ numSlots int }

func (foldSlotsOp) NumInputs() int { return 1 }

func (o foldSlotsOp) Shape(inputs ...*Var) (int, int, bool) {
	in := inputs[0]
	if in == nil || o.numSlots <= 0 || in.Val.Rows%o.numSlots != 0 {
		return 0, 0, false
	}
	return in.Val.Rows / o.numSlots, in.Val.Cols * o.numSlots, true
}

func (o foldSlotsOp) Forward(v *Var) {
	in := v.Inputs[0].Val
	width, batch, slots := v.Val.Rows, in.Cols, o.numSlots
	outCols := v.Val.Cols
	for s := 0; s < slots; s++ {
		for w := 0; w < width; w++ {
			src := in.Data[(s*width+w)*batch : (s*width+w+1)*batch]
			for b, x := range src {
				v.Val.Data[w*outCols+b*slots+s] = x
			}
		}
	}
}

func (o foldSlotsOp) Backward(v *Var) {
	in := v.Inputs[0]
	if !requiresGrad(in) {
		return
	}
	width, batch, slots := v.Val.Rows, in.Val.Cols, o.numSlots
	outCols := v.Val.Cols
	for s := 0; s < slots; s++ {
		for w := 0; w < width; w++ {
			dst := in.Grad.Data[(s*width+w)*batch : (s*width+w+1)*batch]
			for b := range dst {
				dst[b] += v.Grad.Data[w*outCols+b*slots+s]
			}
		}
	}
}

// FoldSlots reshapes a (numSlots*W, B) slot block - numSlots records of
// width W stacked per column - into (W, B*numSlots), one column per
// (batch member b, slot s) at column b*numSlots+s.
func FoldSlots(in *Var, numSlots int) (*Var, error) {
	return newNode(foldSlotsOp{numSlots: numSlots}, in)
}

// unfoldSlotsOp is FoldSlots' inverse: (E, B*numSlots) -> (numSlots*E, B),
// out[s*E+e, b] = in[e, b*numSlots+s].
type unfoldSlotsOp struct{ numSlots int }

func (unfoldSlotsOp) NumInputs() int { return 1 }

func (o unfoldSlotsOp) Shape(inputs ...*Var) (int, int, bool) {
	in := inputs[0]
	if in == nil || o.numSlots <= 0 || in.Val.Cols%o.numSlots != 0 {
		return 0, 0, false
	}
	return in.Val.Rows * o.numSlots, in.Val.Cols / o.numSlots, true
}

func (o unfoldSlotsOp) Forward(v *Var) {
	in := v.Inputs[0].Val
	width, slots := in.Rows, o.numSlots
	batch := v.Val.Cols
	for s := 0; s < slots; s++ {
		for e := 0; e < width; e++ {
			dst := v.Val.Data[(s*width+e)*batch : (s*width+e+1)*batch]
			for b := range dst {
				dst[b] = in.Data[e*in.Cols+b*slots+s]
			}
		}
	}
}

func (o unfoldSlotsOp) Backward(v *Var) {
	in := v.Inputs[0]
	if !requiresGrad(in) {
		return
	}
	width, slots := in.Val.Rows, o.numSlots
	batch := v.Val.Cols
	for s := 0; s < slots; s++ {
		for e := 0; e < width; e++ {
			src := v.Grad.Data[(s*width+e)*batch : (s*width+e+1)*batch]
			for b, g := range src {
				in.Grad.Data[e*in.Val.Cols+b*slots+s] += g
			}
		}
	}
}

// UnfoldSlots is FoldSlots' inverse: (E, B*numSlots) -> (numSlots*E, B),
// concatenating each batch member's numSlots per-slot columns into one.
func UnfoldSlots(in *Var, numSlots int) (*Var, error) {
	return newNode(unfoldSlotsOp{numSlots: numSlots}, in)
}

// poolSlotsOp reduces (E, B*numSlots) to (E, B) over each batch member's
// numSlots columns, by sum or by max. Max routes each output's gradient
// to the first column holding the maximum, recorded in argmax during
// Forward - so each node needs its own *poolSlotsOp (PoolSlots makes one).
type poolSlotsOp struct {
	numSlots int
	max      bool
	argmax   []int
}

func (*poolSlotsOp) NumInputs() int { return 1 }

func (o *poolSlotsOp) Shape(inputs ...*Var) (int, int, bool) {
	in := inputs[0]
	if in == nil || o.numSlots <= 0 || in.Val.Cols%o.numSlots != 0 {
		return 0, 0, false
	}
	return in.Val.Rows, in.Val.Cols / o.numSlots, true
}

func (o *poolSlotsOp) Forward(v *Var) {
	in := v.Inputs[0].Val
	slots, batch := o.numSlots, v.Val.Cols
	if o.max && len(o.argmax) != len(v.Val.Data) {
		o.argmax = make([]int, len(v.Val.Data))
	}
	for e := 0; e < in.Rows; e++ {
		row := in.Data[e*in.Cols : (e+1)*in.Cols]
		for b := 0; b < batch; b++ {
			group := row[b*slots : (b+1)*slots]
			out := e*batch + b
			if o.max {
				best, bestIdx := group[0], 0
				for s, x := range group[1:] {
					if x > best {
						best, bestIdx = x, s+1
					}
				}
				v.Val.Data[out] = best
				o.argmax[out] = bestIdx
				continue
			}
			var sum float32
			for _, x := range group {
				sum += x
			}
			v.Val.Data[out] = sum
		}
	}
}

func (o *poolSlotsOp) Backward(v *Var) {
	in := v.Inputs[0]
	if !requiresGrad(in) {
		return
	}
	slots, batch := o.numSlots, v.Val.Cols
	cols := in.Val.Cols
	for e := 0; e < in.Val.Rows; e++ {
		for b := 0; b < batch; b++ {
			out := e*batch + b
			g := v.Grad.Data[out]
			base := e*cols + b*slots
			if o.max {
				in.Grad.Data[base+o.argmax[out]] += g
				continue
			}
			for s := 0; s < slots; s++ {
				in.Grad.Data[base+s] += g
			}
		}
	}
}

// SumPoolSlots sums (E, B*numSlots) over each batch member's numSlots
// columns, giving (E, B).
func SumPoolSlots(in *Var, numSlots int) (*Var, error) {
	return newNode(&poolSlotsOp{numSlots: numSlots}, in)
}

// MaxPoolSlots takes the elementwise max over each batch member's
// numSlots columns of (E, B*numSlots), giving (E, B).
func MaxPoolSlots(in *Var, numSlots int) (*Var, error) {
	return newNode(&poolSlotsOp{numSlots: numSlots, max: true}, in)
}
