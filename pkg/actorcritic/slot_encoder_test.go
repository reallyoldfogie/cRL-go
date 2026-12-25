package actorcritic

import (
	"bytes"

	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/autograd"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testSlotLayout: 3 plain features, then 4 slots of width 5 (bag 0-2
// pooled, slot 3 concatenated), then 2 more plain features. Record
// column 4 is reserved.
func testSlotLayout() (InputLayout, int) {
	return InputLayout{SlotBlocks: []SlotBlock{{
		Name: "inv", Offset: 3, NumSlots: 4, SlotWidth: 5, HiddenSize: 6, OutSize: 3,
		ReservedCols: []int{4},
		Groups: []SlotGroup{
			{Name: "bag", Start: 0, Count: 3, Pool: SlotPoolSumMax},
			{Name: "hand", Start: 3, Count: 1, Pool: SlotPoolConcat},
		},
	}}}, 3 + 4*5 + 2
}

func setRecord(obs []float32, slot int, rec []float32) {
	copy(obs[3+slot*5:3+slot*5+5], rec)
}

func TestInputLayoutValidateAndSizes(t *testing.T) {
	layout, obsSize := testSlotLayout()
	require.NoError(t, layout.Validate(obsSize))
	// bag: 2*3, hand: 1*3 -> 9 encoded; 5 plain.
	assert.Equal(t, 9, layout.SlotBlocks[0].EncodedSize())
	assert.Equal(t, 14, layout.TrunkInputSize(obsSize))

	assert.Error(t, layout.Validate(obsSize-3), "block runs past the observation")

	bad := layout
	bad.SlotBlocks = []SlotBlock{cloneSlotBlock(layout.SlotBlocks[0])}
	bad.SlotBlocks[0].Groups = bad.SlotBlocks[0].Groups[:1]
	assert.Error(t, bad.Validate(obsSize), "groups must cover every slot")

	bad.SlotBlocks[0] = cloneSlotBlock(layout.SlotBlocks[0])
	bad.SlotBlocks[0].ReservedCols = []int{0}
	assert.Error(t, bad.Validate(obsSize), "presence can't be reserved")
}

func TestParamsWithLayoutSizesAndReservedColumns(t *testing.T) {
	layout, obsSize := testSlotLayout()
	p, err := NewParamsWithLayout(rand.New(rand.NewPCG(1, 2)), layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	assert.Equal(t, obsSize, p.InputSize())
	assert.Equal(t, 14, p.TrunkInputSize())
	assert.Equal(t, layout, p.Layout())
	w1 := p.Encoders[0].W1
	for r := 0; r < w1.Rows; r++ {
		assert.Zero(t, w1.Data[r*w1.Cols+4], "reserved column starts at zero")
	}

	snap := p.Snapshot()
	require.Len(t, snap.Encoders, 1)
	snap.Encoders[0].W1.Data[0] += 1
	assert.NotEqual(t, snap.Encoders[0].W1.Data[0], p.Encoders[0].W1.Data[0], "Snapshot must deep-copy encoders")
}

// trunkInput runs only the encoder stage on obs and returns the trunk
// input it produces.
func trunkInput(t *testing.T, p *Params, obs []float32) []float32 {
	t.Helper()
	in := autograd.NewVar(len(obs), 1, autograd.FlagNone)
	copy(in.Val.Data, obs)
	c := &chain{}
	out := c.encodeInput(in, buildEncoderVars(p.Encoders, autograd.Constant))
	require.NoError(t, c.err)
	autograd.BuildGraph(out).Forward()
	require.Equal(t, p.TrunkInputSize(), out.Val.Rows)
	return append([]float32(nil), out.Val.Data...)
}

// TestSlotEncoderSemantics: pooled bag slots are permutation-invariant,
// an empty slot contributes nothing whatever its other features hold, a
// concatenated slot is not interchangeable with a bag slot, and plain
// features pass through after the encoded outputs, in order.
func TestSlotEncoderSemantics(t *testing.T) {
	layout, obsSize := testSlotLayout()
	p, err := NewParamsWithLayout(rand.New(rand.NewPCG(3, 4)), layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	// Make every encoder unit live for these inputs, so "no change" can
	// only come from the semantics under test, never from dead ReLUs.
	e := p.Encoders[0]
	e.B1.Fill(2)
	e.B2.Fill(1)

	obs := make([]float32, obsSize)
	obs[0], obs[1], obs[2], obs[23], obs[24] = 0.3, -0.2, 0.5, 0.1, 0.9
	a := []float32{1, 0.4, -0.7, 0.2, 0}
	b := []float32{1, -0.5, 0.3, 0.8, 0}
	setRecord(obs, 0, a)
	setRecord(obs, 1, b)
	base := trunkInput(t, p, obs)
	assert.Equal(t, []float32{0.3, -0.2, 0.5, 0.1, 0.9}, base[9:], "plain features follow the 9 encoded values, in observation order")

	swapped := append([]float32(nil), obs...)
	setRecord(swapped, 0, b)
	setRecord(swapped, 1, a)
	assert.InDeltaSlice(t, base, trunkInput(t, p, swapped), 1e-6, "bag pooling must be permutation-invariant")

	noisyEmpty := append([]float32(nil), obs...)
	setRecord(noisyEmpty, 2, []float32{0, 5, -5, 3, 0})
	assert.InDeltaSlice(t, base, trunkInput(t, p, noisyEmpty), 1e-6, "an empty slot (presence 0) must contribute nothing")
	assert.Equal(t, []float32{0, 0, 0}, base[6:9], "an empty concatenated slot encodes to exactly zero")

	inHand := append([]float32(nil), obs...)
	setRecord(inHand, 1, make([]float32, 5))
	setRecord(inHand, 3, b)
	moved := trunkInput(t, p, inHand)
	assert.NotEqual(t, base[:6], moved[:6], "the bag's pooled values change when b leaves it")
	assert.NotEqual(t, []float32{0, 0, 0}, moved[6:9], "b now occupies the hand slot")

	// The full network runs on the raw observation.
	net, err := NewInferenceNetwork(p)
	require.NoError(t, err)
	copy(net.Input.Val.Data, obs)
	net.Graph.Forward()
}

// TestSlotEncoderGradientsMatchFiniteDifferences checks the encoder's
// weights train through the full trunk: analytic value-head gradients
// for every encoder matrix agree with central differences.
func TestSlotEncoderGradientsMatchFiniteDifferences(t *testing.T) {
	layout, obsSize := testSlotLayout()
	rng := rand.New(rand.NewPCG(5, 6))
	p, err := NewParamsWithLayout(rng, layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	net, err := NewTrainingNetwork(p)
	require.NoError(t, err)

	obs := make([]float32, obsSize)
	for i := range obs {
		obs[i] = rng.Float32()*2 - 1
	}
	for s := 0; s < 4; s++ {
		obs[3+s*5] = 1 // every slot present
		obs[3+s*5+4] = 0
	}
	copy(net.Input.Val.Data, obs)
	graph := autograd.BuildGraph(net.ValueOutput)
	net.ZeroGrad()
	graph.Forward()
	graph.Backward()

	var encoderVarsSeen int
	for _, ev := range net.params.Encoders {
		for _, v := range ev.all() {
			encoderVarsSeen++
			for i := range v.Val.Data {
				orig := v.Val.Data[i]
				const eps = 1e-3
				v.Val.Data[i] = orig + eps
				graph.Forward()
				plus := float64(net.ValueOutput.Val.Data[0])
				v.Val.Data[i] = orig - eps
				graph.Forward()
				minus := float64(net.ValueOutput.Val.Data[0])
				v.Val.Data[i] = orig
				numeric := (plus - minus) / (2 * eps)
				assert.InDelta(t, numeric, float64(v.Grad.Data[i]), 2e-2, "encoder var element %d", i)
			}
		}
	}
	assert.Equal(t, 4+2, encoderVarsSeen, "W1, B1, W2, B2 and one bias per group")
	assert.Len(t, net.Parameters(), len(p.Hidden)*2+4+6, "encoder vars are trainable parameters")
}

// TestRecurrentSlotEncoderBatchMatchesSingleSample: a batched chunk
// training network (columns = sequences) gives every column exactly what
// single-sample inference gives that column's observation - the fold,
// pool and unfold ops keep batch members apart.
func TestRecurrentSlotEncoderBatchMatchesSingleSample(t *testing.T) {
	layout, obsSize := testSlotLayout()
	rng := rand.New(rand.NewPCG(7, 8))
	p, err := NewRecurrentParamsWithLayout(rng, layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	assert.Equal(t, obsSize, p.InputSize())
	require.Len(t, p.PolicyTrunk.Encoders, 1)
	require.Len(t, p.ValueTrunk.Encoders, 1)
	assert.NotSame(t, p.PolicyTrunk.Encoders[0], p.ValueTrunk.Encoders[0], "policy and value trunks get separate encoders")

	const batch = 3
	chunk, err := NewRecurrentChunkTrainingNetwork(p, 1, batch)
	require.NoError(t, err)
	observations := make([][]float32, batch)
	for b := range observations {
		obs := make([]float32, obsSize)
		for i := range obs {
			obs[i] = rng.Float32()*2 - 1
		}
		for s := 0; s < 4; s++ {
			obs[3+s*5] = float32(rng.IntN(2))
		}
		observations[b] = obs
		chunk.Input[0].Val.SetColumn(b, obs)
	}
	autograd.BuildGraphMulti(chunk.PolicyOutput[0], chunk.ValueOutput[0]).Forward()

	single, err := NewRecurrentInferenceNetwork(p)
	require.NoError(t, err)
	for b, obs := range observations {
		copy(single.Input.Val.Data, obs)
		single.Graph.Forward()
		policy := make([]float32, chunk.PolicyOutput[0].Val.Rows)
		chunk.PolicyOutput[0].Val.Column(b, policy)
		assert.InDeltaSlice(t, single.PolicyOutput.Val.Data, policy, 1e-5, "policy, batch column %d", b)
		value := make([]float32, 1)
		chunk.ValueOutput[0].Val.Column(b, value)
		assert.InDelta(t, single.ValueOutput.Val.Data[0], value[0], 1e-5, "value, batch column %d", b)
	}
	assert.Len(t, chunk.PolicyParameters(), len(p.PolicyTrunk.Hidden)*2+4+12+6, "policy params include its encoder")
}

func TestSlotEncoderCheckpointRoundTrip(t *testing.T) {
	layout, obsSize := testSlotLayout()
	rng := rand.New(rand.NewPCG(9, 10))
	p, err := NewParamsWithLayout(rng, layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	var buf bytes.Buffer
	require.NoError(t, p.Save(&buf, "env", checkpoint.Metadata{}))
	loaded, _, err := Load(&buf, "env")
	require.NoError(t, err)
	assert.Equal(t, p.InputSize(), loaded.InputSize())
	assert.Equal(t, p.TrunkInputSize(), loaded.TrunkInputSize())
	assert.Equal(t, layout, loaded.Layout())
	require.Len(t, loaded.Encoders, 1)
	for i, m := range p.Encoders[0].matrices() {
		assert.Equal(t, m.Data, loaded.Encoders[0].matrices()[i].Data, "encoder matrix %d", i)
	}

	rp, err := NewRecurrentParamsWithLayout(rng, layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	buf.Reset()
	require.NoError(t, rp.Save(&buf, "env", checkpoint.Metadata{}))
	rloaded, _, err := RecurrentLoad(&buf, "env")
	require.NoError(t, err)
	assert.Equal(t, layout, rloaded.PolicyTrunk.Layout())
	assert.Equal(t, layout, rloaded.ValueTrunk.Layout())
	assert.Equal(t, rp.ValueTrunk.Encoders[0].W1.Data, rloaded.ValueTrunk.Encoders[0].W1.Data)
	assert.NotEqual(t, rloaded.PolicyTrunk.Encoders[0].W1.Data, rloaded.ValueTrunk.Encoders[0].W1.Data, "trunks keep their own encoders")

	// A checkpoint with no encoders still loads as before.
	plain := NewParams(rng, obsSize, 8, 4, 2)
	buf.Reset()
	require.NoError(t, plain.Save(&buf, "env", checkpoint.Metadata{}))
	assert.NotContains(t, buf.String(), "slot_encoders")
	plainLoaded, _, err := Load(&buf, "env")
	require.NoError(t, err)
	assert.Nil(t, plainLoaded.Encoders)
}

// TestExpandWithSlotEncoders: growing the observation by appending plain
// features keeps the network's function on zero-valued new features, and
// the encoders survive.
func TestExpandWithSlotEncoders(t *testing.T) {
	layout, obsSize := testSlotLayout()
	rng := rand.New(rand.NewPCG(11, 12))
	rp, err := NewRecurrentParamsWithLayout(rng, layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	expanded, err := ExpandRecurrentParams(rp, obsSize+3, 4)
	require.NoError(t, err)
	assert.Equal(t, obsSize+3, expanded.InputSize())
	assert.Equal(t, rp.PolicyTrunk.TrunkInputSize()+3, expanded.PolicyTrunk.TrunkInputSize())
	assert.Equal(t, layout, expanded.PolicyTrunk.Layout())

	obs := make([]float32, obsSize)
	for i := range obs {
		obs[i] = rng.Float32()*2 - 1
	}
	before, err := NewRecurrentInferenceNetwork(rp)
	require.NoError(t, err)
	copy(before.Input.Val.Data, obs)
	before.Graph.Forward()
	after, err := NewRecurrentInferenceNetwork(expanded)
	require.NoError(t, err)
	copy(after.Input.Val.Data, obs) // the 3 new trailing features stay zero
	after.Graph.Forward()
	assert.InDeltaSlice(t, before.PolicyOutput.Val.Data, after.PolicyOutput.Val.Data, 1e-6)
	assert.InDelta(t, before.ValueOutput.Val.Data[0], after.ValueOutput.Val.Data[0], 1e-6)

	grown, err := GrowRecurrentInputSize(rp, 2)
	require.NoError(t, err)
	assert.Equal(t, obsSize+2, grown.InputSize())
	assert.Equal(t, layout, grown.ValueTrunk.Layout())
}

func TestEncodeObservationMatchesForwardEncoder(t *testing.T) {
	layout, obsSize := testSlotLayout()
	p, err := NewParamsWithLayout(rand.New(rand.NewPCG(9, 9)), layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	obs := make([]float32, obsSize)
	for i := range obs {
		obs[i] = float32(i%7) * 0.1
	}
	got, err := p.EncodeObservation(obs)
	require.NoError(t, err)
	assert.Equal(t, trunkInput(t, p, obs), got)
	_, err = p.EncodeObservation(obs[:3])
	assert.Error(t, err)

	plain := NewParams(rand.New(rand.NewPCG(1, 1)), 5, 4, 3, 1)
	same, err := plain.EncodeObservation([]float32{1, 2, 3, 4, 5})
	require.NoError(t, err)
	assert.Equal(t, []float32{1, 2, 3, 4, 5}, same)
}
