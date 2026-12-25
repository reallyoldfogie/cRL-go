package actorcritic

import (
	"fmt"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/autograd"
	"github.com/reallyoldfogie/cRL-go/pkg/mat"
)

// A slot encoder lets an observation carry a block of fixed-width,
// per-slot records (e.g. one record per inventory slot) that a single
// learned MLP - shared by every slot - encodes before the trunk sees
// them. Per-slot detail is kept in full, the parameter cost is one small
// MLP rather than a first-layer column per raw feature, and the encoding
// of a group of interchangeable slots (a bag) is permutation-invariant.
//
// For each SlotBlock, each SlotGroup's records are encoded with
//
//	h = relu(W2 * relu(W1*r + B1 + GroupBias[g]) + B2)
//
// multiplied by the record's presence feature (record index 0, so an
// empty slot contributes exactly zero), then either sum- and max-pooled
// over the group's slots (SlotPoolSumMax: 2*OutSize values) or
// concatenated in slot order (SlotPoolConcat: Count*OutSize values).
//
// The trunk's first layer then sees
//
//	[block 0's group outputs..., block 1's..., every observation feature
//	 outside any slot block, in observation order]
//
// Encoded outputs come first so that an observation growing by
// appending features (this repo's append-only rule) grows the trunk
// input at its end, exactly where ExpandParams zero-pads.

// SlotPool is how a SlotGroup's encoded slots are combined.
type SlotPool string

const (
	// SlotPoolSumMax sums and max-pools the group's encoded slots:
	// permutation-invariant, 2*OutSize values.
	SlotPoolSumMax SlotPool = "sum_max"
	// SlotPoolConcat concatenates the group's encoded slots in slot
	// order: Count*OutSize values.
	SlotPoolConcat SlotPool = "concat"
)

// SlotGroup is a contiguous range of a block's slots that share one
// learned group bias and one pooling rule.
type SlotGroup struct {
	Name  string   `json:"name"`
	Start int      `json:"start"`
	Count int      `json:"count"`
	Pool  SlotPool `json:"pool"`
}

// SlotBlock describes NumSlots records of SlotWidth features each,
// stored contiguously at observation rows [Offset, Offset+NumSlots*SlotWidth).
// Record feature 0 must be the slot's presence (1 = occupied, 0 = empty).
// ReservedCols lists record features reserved for future use: their W1
// columns start at zero, so filling one later starts neutral. Groups must
// cover every slot exactly once, in order.
type SlotBlock struct {
	Name         string      `json:"name"`
	Offset       int         `json:"offset"`
	NumSlots     int         `json:"num_slots"`
	SlotWidth    int         `json:"slot_width"`
	HiddenSize   int         `json:"hidden_size"`
	OutSize      int         `json:"out_size"`
	ReservedCols []int       `json:"reserved_cols,omitempty"`
	Groups       []SlotGroup `json:"groups"`
}

// InputLayout lists an observation's slot blocks. The zero value (no
// blocks) means no encoder: today's plain-MLP-input behavior.
type InputLayout struct {
	SlotBlocks []SlotBlock `json:"slot_blocks,omitempty"`
}

func (b SlotBlock) rawSize() int { return b.NumSlots * b.SlotWidth }

// EncodedSize is how many trunk inputs this block produces.
func (b SlotBlock) EncodedSize() int {
	n := 0
	for _, g := range b.Groups {
		if g.Pool == SlotPoolConcat {
			n += g.Count * b.OutSize
		} else {
			n += 2 * b.OutSize
		}
	}
	return n
}

// Validate checks the layout against an observation of inputSize
// features.
func (l InputLayout) Validate(inputSize int) error {
	end := 0
	for i, b := range l.SlotBlocks {
		if b.NumSlots <= 0 || b.SlotWidth <= 0 || b.HiddenSize <= 0 || b.OutSize <= 0 {
			return fmt.Errorf("actorcritic: slot block %d (%s): sizes must be positive", i, b.Name)
		}
		if b.Offset < end {
			return fmt.Errorf("actorcritic: slot block %d (%s): offset %d overlaps or precedes the previous block (ends at %d)", i, b.Name, b.Offset, end)
		}
		end = b.Offset + b.rawSize()
		if end > inputSize {
			return fmt.Errorf("actorcritic: slot block %d (%s): ends at %d, past the observation's %d features", i, b.Name, end, inputSize)
		}
		next := 0
		for _, g := range b.Groups {
			if g.Start != next || g.Count <= 0 {
				return fmt.Errorf("actorcritic: slot block %d (%s): group %q must start at slot %d with a positive count", i, b.Name, g.Name, next)
			}
			if g.Pool != SlotPoolSumMax && g.Pool != SlotPoolConcat {
				return fmt.Errorf("actorcritic: slot block %d (%s): group %q has unknown pool %q", i, b.Name, g.Name, g.Pool)
			}
			next += g.Count
		}
		if next != b.NumSlots {
			return fmt.Errorf("actorcritic: slot block %d (%s): groups cover %d of %d slots", i, b.Name, next, b.NumSlots)
		}
		for _, c := range b.ReservedCols {
			if c <= 0 || c >= b.SlotWidth {
				return fmt.Errorf("actorcritic: slot block %d (%s): reserved column %d out of range (0 is presence)", i, b.Name, c)
			}
		}
	}
	return nil
}

// TrunkInputSize is the width of the trunk's first layer for an
// observation of inputSize features under this layout.
func (l InputLayout) TrunkInputSize(inputSize int) int {
	n := inputSize
	for _, b := range l.SlotBlocks {
		n += b.EncodedSize() - b.rawSize()
	}
	return n
}

// SlotBlockEncoder holds one SlotBlock's shared encoder weights.
type SlotBlockEncoder struct {
	Block     SlotBlock
	W1, B1    *mat.Matrix // HiddenSize x SlotWidth, HiddenSize x 1
	W2, B2    *mat.Matrix // OutSize x HiddenSize, OutSize x 1
	GroupBias []*mat.Matrix
}

func newSlotBlockEncoder(rng *rand.Rand, b SlotBlock) *SlotBlockEncoder {
	e := &SlotBlockEncoder{
		Block: b,
		W1:    mat.New(b.HiddenSize, b.SlotWidth),
		B1:    mat.New(b.HiddenSize, 1),
		W2:    mat.New(b.OutSize, b.HiddenSize),
		B2:    mat.New(b.OutSize, 1),
	}
	e.W1.FillRand(rng, -xavierBound(b.SlotWidth, b.HiddenSize), xavierBound(b.SlotWidth, b.HiddenSize))
	for _, c := range b.ReservedCols {
		for r := 0; r < b.HiddenSize; r++ {
			e.W1.Data[r*b.SlotWidth+c] = 0
		}
	}
	e.W2.FillRand(rng, -xavierBound(b.HiddenSize, b.OutSize), xavierBound(b.HiddenSize, b.OutSize))
	for range b.Groups {
		e.GroupBias = append(e.GroupBias, mat.New(b.HiddenSize, 1))
	}
	return e
}

func (e *SlotBlockEncoder) clone() *SlotBlockEncoder {
	out := &SlotBlockEncoder{
		Block: cloneSlotBlock(e.Block),
		W1:    cloneMatrix(e.W1), B1: cloneMatrix(e.B1),
		W2: cloneMatrix(e.W2), B2: cloneMatrix(e.B2),
	}
	for _, g := range e.GroupBias {
		out.GroupBias = append(out.GroupBias, cloneMatrix(g))
	}
	return out
}

func cloneSlotBlock(b SlotBlock) SlotBlock {
	b.ReservedCols = append([]int(nil), b.ReservedCols...)
	b.Groups = append([]SlotGroup(nil), b.Groups...)
	return b
}

func cloneEncoders(encoders []*SlotBlockEncoder) []*SlotBlockEncoder {
	if encoders == nil {
		return nil
	}
	out := make([]*SlotBlockEncoder, len(encoders))
	for i, e := range encoders {
		out[i] = e.clone()
	}
	return out
}

// matrices lists every trainable matrix, in a fixed order (checkpoints
// and the autograd parameter list both rely on it).
func (e *SlotBlockEncoder) matrices() []*mat.Matrix {
	return append([]*mat.Matrix{e.W1, e.B1, e.W2, e.B2}, e.GroupBias...)
}

// NewEncoders builds freshly initialized encoders for layout. It returns
// nil for an empty layout.
func NewEncoders(rng *rand.Rand, layout InputLayout) []*SlotBlockEncoder {
	if len(layout.SlotBlocks) == 0 {
		return nil
	}
	out := make([]*SlotBlockEncoder, len(layout.SlotBlocks))
	for i, b := range layout.SlotBlocks {
		out[i] = newSlotBlockEncoder(rng, cloneSlotBlock(b))
	}
	return out
}

func layoutOf(encoders []*SlotBlockEncoder) InputLayout {
	var l InputLayout
	for _, e := range encoders {
		l.SlotBlocks = append(l.SlotBlocks, e.Block)
	}
	return l
}

// observationSize recovers the observation length from a trunk input
// width and its encoders.
func observationSize(trunkInputSize int, encoders []*SlotBlockEncoder) int {
	n := trunkInputSize
	for _, e := range encoders {
		n += e.Block.rawSize() - e.Block.EncodedSize()
	}
	return n
}

// encoderVars is one SlotBlockEncoder wrapped for an autograd graph.
type encoderVars struct {
	block     SlotBlock
	w1, b1    *autograd.Var
	w2, b2    *autograd.Var
	groupBias []*autograd.Var
}

func (e encoderVars) all() []*autograd.Var {
	return append([]*autograd.Var{e.w1, e.b1, e.w2, e.b2}, e.groupBias...)
}

func buildEncoderVars(encoders []*SlotBlockEncoder, wrap func(*mat.Matrix) *autograd.Var) []encoderVars {
	if len(encoders) == 0 {
		return nil
	}
	out := make([]encoderVars, len(encoders))
	for i, e := range encoders {
		ev := encoderVars{block: e.Block, w1: wrap(e.W1), b1: wrap(e.B1), w2: wrap(e.W2), b2: wrap(e.B2)}
		for _, g := range e.GroupBias {
			ev.groupBias = append(ev.groupBias, wrap(g))
		}
		out[i] = ev
	}
	return out
}

func (c *chain) call(f func() (*autograd.Var, error)) *autograd.Var {
	if c.err != nil {
		return nil
	}
	v, err := f()
	c.err = err
	return v
}

// encodeInput maps an observation batch (features x batch) to the trunk
// input. With no encoders it returns input unchanged.
func (c *chain) encodeInput(input *autograd.Var, encoders []encoderVars) *autograd.Var {
	if len(encoders) == 0 || c.err != nil {
		return input
	}
	var parts []*autograd.Var
	var flat []*autograd.Var
	pos := 0
	for _, e := range encoders {
		b := e.block
		if b.Offset > pos {
			flat = append(flat, c.call(func() (*autograd.Var, error) { return autograd.RowSlice(input, pos, b.Offset-pos) }))
		}
		for gi, g := range b.Groups {
			pool := autograd.SlotPoolConcatenate
			if g.Pool == SlotPoolSumMax {
				pool = autograd.SlotPoolSumThenMax
			}
			spec := autograd.SlotEncodeSpec{Offset: b.Offset + g.Start*b.SlotWidth, Width: b.SlotWidth, Count: g.Count, Pool: pool}
			parts = append(parts, c.call(func() (*autograd.Var, error) {
				return autograd.SlotEncode(input, e.w1, e.b1, e.groupBias[gi], e.w2, e.b2, spec)
			}))
		}
		pos = b.Offset + b.rawSize()
	}
	if c.err != nil {
		return nil
	}
	if rows := input.Val.Rows; pos < rows {
		flat = append(flat, c.call(func() (*autograd.Var, error) { return autograd.RowSlice(input, pos, rows-pos) }))
	}
	all := append(parts, flat...)
	return c.call(func() (*autograd.Var, error) { return autograd.ConcatRows(all...) })
}

// SlotEncoderData is one SlotBlockEncoder's checkpoint form, exported so
// packages with their own checkpoint formats (pkg/hierarchical) can embed it.
type SlotEncoderData struct {
	Block     SlotBlock   `json:"block"`
	W1        []float32   `json:"w1"`
	B1        []float32   `json:"b1"`
	W2        []float32   `json:"w2"`
	B2        []float32   `json:"b2"`
	GroupBias [][]float32 `json:"group_bias"`
}

func encoderDataFrom(encoders []*SlotBlockEncoder) []SlotEncoderData {
	if len(encoders) == 0 {
		return nil
	}
	out := make([]SlotEncoderData, len(encoders))
	for i, e := range encoders {
		d := SlotEncoderData{Block: e.Block, W1: e.W1.Data, B1: e.B1.Data, W2: e.W2.Data, B2: e.B2.Data}
		for _, g := range e.GroupBias {
			d.GroupBias = append(d.GroupBias, g.Data)
		}
		out[i] = d
	}
	return out
}

// encodersFromData rebuilds checkpointed encoders, validating their
// layout against an observation of inputSize features.
func encodersFromData(data []SlotEncoderData, inputSize int) ([]*SlotBlockEncoder, error) {
	if len(data) == 0 {
		return nil, nil
	}
	var layout InputLayout
	for _, d := range data {
		layout.SlotBlocks = append(layout.SlotBlocks, d.Block)
	}
	if err := layout.Validate(inputSize); err != nil {
		return nil, fmt.Errorf("actorcritic: loading checkpoint: %w", err)
	}
	out := make([]*SlotBlockEncoder, len(data))
	for i, d := range data {
		b := cloneSlotBlock(d.Block)
		e := &SlotBlockEncoder{
			Block: b,
			W1:    mat.New(b.HiddenSize, b.SlotWidth), B1: mat.New(b.HiddenSize, 1),
			W2: mat.New(b.OutSize, b.HiddenSize), B2: mat.New(b.OutSize, 1),
		}
		if len(d.GroupBias) != len(b.Groups) {
			return nil, fmt.Errorf("actorcritic: loading checkpoint: slot encoder %d has %d group biases, want %d", i, len(d.GroupBias), len(b.Groups))
		}
		fields := []checkpointField{
			{name: fmt.Sprintf("slot_encoders[%d].w1", i), dst: e.W1, src: d.W1},
			{name: fmt.Sprintf("slot_encoders[%d].b1", i), dst: e.B1, src: d.B1},
			{name: fmt.Sprintf("slot_encoders[%d].w2", i), dst: e.W2, src: d.W2},
			{name: fmt.Sprintf("slot_encoders[%d].b2", i), dst: e.B2, src: d.B2},
		}
		for gi, g := range d.GroupBias {
			bias := mat.New(b.HiddenSize, 1)
			e.GroupBias = append(e.GroupBias, bias)
			fields = append(fields, checkpointField{name: fmt.Sprintf("slot_encoders[%d].group_bias[%d]", i, gi), dst: bias, src: g})
		}
		for _, f := range fields {
			if err := copyField(f); err != nil {
				return nil, err
			}
		}
		out[i] = e
	}
	return out, nil
}

// EncoderCheckpointData returns p's encoders in checkpoint form (nil
// without encoders).
func (p *Params) EncoderCheckpointData() []SlotEncoderData { return encoderDataFrom(p.Encoders) }

// EncodersFromCheckpointData rebuilds encoders saved by
// EncoderCheckpointData, validating them against an observation of
// inputSize features. Pair the result with a first hidden layer of
// TrunkInputSizeFor(inputSize, encoders) columns.
func EncodersFromCheckpointData(data []SlotEncoderData, inputSize int) ([]*SlotBlockEncoder, error) {
	return encodersFromData(data, inputSize)
}

// TrunkInputSizeFor is the first hidden layer's width for an observation
// of inputSize features read through encoders.
func TrunkInputSizeFor(inputSize int, encoders []*SlotBlockEncoder) int {
	return layoutOf(encoders).TrunkInputSize(inputSize)
}

// Equal reports whether two layouts describe the same encoder structure
// (nil and empty slices compare equal).
func (l InputLayout) Equal(o InputLayout) bool {
	norm := func(x InputLayout) InputLayout {
		var out InputLayout
		for _, b := range x.SlotBlocks {
			out.SlotBlocks = append(out.SlotBlocks, cloneSlotBlock(b))
		}
		return out
	}
	a, b := norm(l), norm(o)
	if len(a.SlotBlocks) != len(b.SlotBlocks) {
		return false
	}
	for i := range a.SlotBlocks {
		x, y := a.SlotBlocks[i], b.SlotBlocks[i]
		if x.Name != y.Name || x.Offset != y.Offset || x.NumSlots != y.NumSlots || x.SlotWidth != y.SlotWidth ||
			x.HiddenSize != y.HiddenSize || x.OutSize != y.OutSize ||
			len(x.ReservedCols) != len(y.ReservedCols) || len(x.Groups) != len(y.Groups) {
			return false
		}
		for j := range x.ReservedCols {
			if x.ReservedCols[j] != y.ReservedCols[j] {
				return false
			}
		}
		for j := range x.Groups {
			if x.Groups[j] != y.Groups[j] {
				return false
			}
		}
	}
	return true
}

// EncodeObservation runs p's slot encoders (the same graph the forward
// pass uses) on one observation and returns the trunk input Hidden[0]
// reads. Without encoders it returns a copy of obs. For diagnostics that
// walk the trunk by hand (e.g. dead-unit probes); training and inference
// go through the forward pass instead.
func (p *Params) EncodeObservation(obs []float32) ([]float32, error) {
	if len(obs) != p.InputSize() {
		return nil, fmt.Errorf("actorcritic: EncodeObservation: got %d features, network takes %d", len(obs), p.InputSize())
	}
	if len(p.Encoders) == 0 {
		return append([]float32(nil), obs...), nil
	}
	in := autograd.NewVar(len(obs), 1, autograd.FlagNone)
	copy(in.Val.Data, obs)
	c := &chain{}
	out := c.encodeInput(in, buildEncoderVars(p.Encoders, autograd.Constant))
	if c.err != nil {
		return nil, c.err
	}
	autograd.BuildGraph(out).Forward()
	return append([]float32(nil), out.Val.Data...), nil
}
