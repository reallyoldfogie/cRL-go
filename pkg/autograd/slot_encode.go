package autograd

import "fmt"

// SlotPool selects how SlotEncode combines a group's per-slot outputs.
type SlotPool int

const (
	// SlotPoolConcatenate keeps every slot's output, slot-major:
	// out[s*E+e, b] (UnfoldSlots' layout).
	SlotPoolConcatenate SlotPool = iota
	// SlotPoolSumThenMax sums the slots' outputs into rows 0..E-1 and
	// takes their elementwise max into rows E..2E-1 (SumPoolSlots then
	// MaxPoolSlots, concatenated).
	SlotPoolSumThenMax
)

// SlotEncodeSpec places one group of slot records inside an
// observation: Count records of Width features starting at row Offset.
// Feature 0 of every record is its presence.
type SlotEncodeSpec struct {
	Offset, Width, Count int
	Pool                 SlotPool
}

// SlotEncode applies one shared two-layer encoder to every slot record
// of a group and pools the results - in one graph node:
//
//	h1 = relu(W1·rec + b1 + groupBias)
//	y  = presence · relu(W2·h1 + b2)
//
// It computes exactly what RowSlice, FoldSlots, MatMul, AddBias, ReLU,
// MulBroadcastCols and the pool/unfold ops compute when chained, but
// keeps only the two hidden activations between the forward and the
// backward pass instead of a value and a gradient matrix for each of
// the ten or so intermediate nodes. That matters in an unrolled
// recurrent training graph, which holds one copy per timestep. Records
// are read in place from x, never copied.
//
// A record whose presence is 0 contributes nothing and receives no
// weight gradient; unless x itself requires a gradient, its hidden
// activations are not computed at all.
//
// Shapes: x (F, B); w1 (H, Width); b1, groupBias (H, 1); w2 (E, H);
// b2 (E, 1). The result is (Count*E, B) or (2E, B) by spec.Pool.
func SlotEncode(x, w1, b1, groupBias, w2, b2 *Var, spec SlotEncodeSpec) (*Var, error) {
	if spec.Pool != SlotPoolConcatenate && spec.Pool != SlotPoolSumThenMax {
		return nil, fmt.Errorf("autograd: SlotEncode: unknown pool %d", spec.Pool)
	}
	return newNode(&slotEncodeOp{spec: spec}, x, w1, b1, groupBias, w2, b2)
}

type slotEncodeOp struct {
	spec SlotEncodeSpec
	// h1 (H x B*Count) and h2 (E x B*Count) are the post-ReLU hidden
	// activations, column b*Count+s; argmax (E x B) is the slot each max
	// came from (the first one holding it, as MaxPoolSlots does).
	h1, h2 []float32
	argmax []int
}

func (*slotEncodeOp) NumInputs() int { return 6 }

func (o *slotEncodeOp) Shape(inputs ...*Var) (int, int, bool) {
	for _, in := range inputs {
		if in == nil {
			return 0, 0, false
		}
	}
	x, w1, b1, gb, w2, b2 := inputs[0].Val, inputs[1].Val, inputs[2].Val, inputs[3].Val, inputs[4].Val, inputs[5].Val
	s := o.spec
	if s.Width <= 0 || s.Count <= 0 || s.Offset < 0 || s.Offset+s.Width*s.Count > x.Rows {
		return 0, 0, false
	}
	hidden, out := w1.Rows, w2.Rows
	if w1.Cols != s.Width || b1.Rows != hidden || b1.Cols != 1 || gb.Rows != hidden || gb.Cols != 1 ||
		w2.Cols != hidden || b2.Rows != out || b2.Cols != 1 {
		return 0, 0, false
	}
	if s.Pool == SlotPoolConcatenate {
		return s.Count * out, x.Cols, true
	}
	return 2 * out, x.Cols, true
}

// record copies column b's slot-s record out of x into dst.
func (o *slotEncodeOp) record(x []float32, cols, b, s int, dst []float32) {
	base := o.spec.Offset + s*o.spec.Width
	for k := range dst {
		dst[k] = x[(base+k)*cols+b]
	}
}

func (o *slotEncodeOp) Forward(v *Var) {
	x, w1, b1, gb, w2, b2 := v.Inputs[0].Val, v.Inputs[1].Val, v.Inputs[2].Val, v.Inputs[3].Val, v.Inputs[4].Val, v.Inputs[5].Val
	width, count, batch := o.spec.Width, o.spec.Count, x.Cols
	hidden, out := w1.Rows, w2.Rows
	cols := batch * count
	if len(o.h1) != hidden*cols {
		o.h1 = make([]float32, hidden*cols)
		o.h2 = make([]float32, out*cols)
	}
	if o.spec.Pool == SlotPoolSumThenMax && len(o.argmax) != out*batch {
		o.argmax = make([]int, out*batch)
	}
	needAll := requiresGrad(v.Inputs[0])
	rec := make([]float32, width)
	nz := make([]int, 0, width)
	z1 := make([]float32, hidden)
	y := make([]float32, out)
	v.Val.Clear()
	for b := 0; b < batch; b++ {
		for s := 0; s < count; s++ {
			col := b*count + s
			o.record(x.Data, batch, b, s, rec)
			presence := rec[0]
			if presence == 0 && !needAll {
				for h := 0; h < hidden; h++ {
					o.h1[h*cols+col] = 0
				}
				for e := 0; e < out; e++ {
					o.h2[e*cols+col] = 0
					y[e] = 0
				}
			} else {
				nz = nz[:0]
				for k, r := range rec {
					if r != 0 {
						nz = append(nz, k)
					}
				}
				for h := 0; h < hidden; h++ {
					row := w1.Data[h*width : (h+1)*width]
					sum := b1.Data[h] + gb.Data[h]
					for _, k := range nz {
						sum += row[k] * rec[k]
					}
					if sum < 0 {
						sum = 0
					}
					z1[h] = sum
					o.h1[h*cols+col] = sum
				}
				for e := 0; e < out; e++ {
					row := w2.Data[e*hidden : (e+1)*hidden]
					sum := b2.Data[e]
					for h, a := range z1 {
						sum += row[h] * a
					}
					if sum < 0 {
						sum = 0
					}
					o.h2[e*cols+col] = sum
					y[e] = presence * sum
				}
			}
			if o.spec.Pool == SlotPoolConcatenate {
				for e := 0; e < out; e++ {
					v.Val.Data[(s*out+e)*batch+b] = y[e]
				}
				continue
			}
			for e := 0; e < out; e++ {
				v.Val.Data[e*batch+b] += y[e]
				maxAt := (out+e)*batch + b
				if s == 0 || y[e] > v.Val.Data[maxAt] {
					v.Val.Data[maxAt] = y[e]
					o.argmax[e*batch+b] = s
				}
			}
		}
	}
}

func (o *slotEncodeOp) Backward(v *Var) {
	xv, w1v, b1v, gbv, w2v, b2v := v.Inputs[0], v.Inputs[1], v.Inputs[2], v.Inputs[3], v.Inputs[4], v.Inputs[5]
	x, w1, w2 := xv.Val, w1v.Val, w2v.Val
	width, count, batch := o.spec.Width, o.spec.Count, x.Cols
	hidden, out := w1.Rows, w2.Rows
	cols := batch * count
	needX := requiresGrad(xv)
	rec := make([]float32, width)
	dy := make([]float32, out)
	dz2 := make([]float32, out)
	dz1 := make([]float32, hidden)
	for b := 0; b < batch; b++ {
		for s := 0; s < count; s++ {
			col := b*count + s
			if o.spec.Pool == SlotPoolConcatenate {
				for e := 0; e < out; e++ {
					dy[e] = v.Grad.Data[(s*out+e)*batch+b]
				}
			} else {
				for e := 0; e < out; e++ {
					g := v.Grad.Data[e*batch+b]
					if o.argmax[e*batch+b] == s {
						g += v.Grad.Data[(out+e)*batch+b]
					}
					dy[e] = g
				}
			}
			o.record(x.Data, batch, b, s, rec)
			presence := rec[0]
			base := o.spec.Offset + s*width
			if needX {
				// d(presence) from y = presence * h2.
				var dp float32
				for e := 0; e < out; e++ {
					dp += dy[e] * o.h2[e*cols+col]
				}
				xv.Grad.Data[base*batch+b] += dp
			}
			if presence == 0 {
				continue // every weight gradient below carries a factor of presence
			}
			anyDz2 := false
			for e := 0; e < out; e++ {
				g := float32(0)
				if o.h2[e*cols+col] > 0 {
					g = dy[e] * presence
				}
				dz2[e] = g
				if g != 0 {
					anyDz2 = true
				}
			}
			if !anyDz2 {
				continue
			}
			for h := 0; h < hidden; h++ {
				dz1[h] = 0
			}
			for e, g := range dz2 {
				if g == 0 {
					continue
				}
				if requiresGrad(b2v) {
					b2v.Grad.Data[e] += g
				}
				wrow := w2.Data[e*hidden : (e+1)*hidden]
				var grow []float32
				if requiresGrad(w2v) {
					grow = w2v.Grad.Data[e*hidden : (e+1)*hidden]
				}
				for h := 0; h < hidden; h++ {
					a := o.h1[h*cols+col]
					if grow != nil {
						grow[h] += g * a
					}
					if a > 0 {
						dz1[h] += g * wrow[h]
					}
				}
			}
			for h, g := range dz1 {
				if g == 0 {
					continue
				}
				if requiresGrad(b1v) {
					b1v.Grad.Data[h] += g
				}
				if requiresGrad(gbv) {
					gbv.Grad.Data[h] += g
				}
				if requiresGrad(w1v) {
					grow := w1v.Grad.Data[h*width : (h+1)*width]
					for k, r := range rec {
						if r != 0 {
							grow[k] += g * r
						}
					}
				}
				if needX {
					wrow := w1.Data[h*width : (h+1)*width]
					for k := 0; k < width; k++ {
						xv.Grad.Data[(base+k)*batch+b] += g * wrow[k]
					}
				}
			}
		}
	}
}
