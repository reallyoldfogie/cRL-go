package onnxexport

import (
	"encoding/json"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/onnxinfer"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

// encoderTestLayout: 2 plain features, 5 slots of width 4 (bag of 3
// pooled, then 2 concatenated "equipment" slots), 3 plain features after.
func encoderTestLayout() (actorcritic.InputLayout, int) {
	return actorcritic.InputLayout{SlotBlocks: []actorcritic.SlotBlock{{
		Name: "inv", Offset: 2, NumSlots: 5, SlotWidth: 4, HiddenSize: 6, OutSize: 3,
		ReservedCols: []int{3},
		Groups: []actorcritic.SlotGroup{
			{Name: "bag", Start: 0, Count: 3, Pool: actorcritic.SlotPoolSumMax},
			{Name: "equipment", Start: 3, Count: 2, Pool: actorcritic.SlotPoolConcat},
		},
	}}}, 2 + 5*4 + 3
}

func encoderTestObservations(rng *rand.Rand, obsSize int) [][]float32 {
	var out [][]float32
	for k := 0; k < 4; k++ {
		obs := make([]float32, obsSize)
		for i := range obs {
			obs[i] = rng.Float32()*4 - 2
		}
		for s := 0; s < 5; s++ {
			obs[2+s*4] = float32(rng.IntN(2)) // presence; some slots empty
		}
		out = append(out, obs)
	}
	return out
}

func runModel(t *testing.T, model proto.Message, inputs map[string]*onnxinfer.Tensor) map[string]*onnxinfer.Tensor {
	t.Helper()
	data, err := proto.Marshal(model)
	require.NoError(t, err)
	loaded, err := onnxinfer.Load(data)
	require.NoError(t, err)
	outs, err := loaded.Run(inputs)
	require.NoError(t, err)
	return outs
}

// TestExportFeedforwardWithSlotEncodersMatchesInferenceNetwork: the
// exported encoder graph computes exactly what actorcritic's does.
func TestExportFeedforwardWithSlotEncodersMatchesInferenceNetwork(t *testing.T) {
	layout, obsSize := encoderTestLayout()
	rng := rand.New(rand.NewPCG(1, 2))
	params, err := actorcritic.NewParamsWithLayout(rng, layout, obsSize, 5, 4, 2)
	require.NoError(t, err)
	// Non-zero biases so the folded B1+GroupBias path is exercised.
	for _, g := range params.Encoders[0].GroupBias {
		g.FillRand(rng, -0.5, 0.5)
	}
	params.Encoders[0].B1.FillRand(rng, -0.5, 0.5)

	net, err := actorcritic.NewInferenceNetwork(params)
	require.NoError(t, err)
	model, err := ExportFeedforward(params, "test-env:v1")
	require.NoError(t, err)

	for _, obs := range encoderTestObservations(rng, obsSize) {
		copy(net.Input.Val.Data, obs)
		net.Graph.Forward()
		outs := runModel(t, model, map[string]*onnxinfer.Tensor{
			ObservationInputName: {Dims: []int64{1, int64(obsSize)}, Data: obs},
		})
		assert.InDeltaSlice(t, net.PolicyOutput.Val.Data, outs[PolicyOutputName].Data, 1e-5)
		assert.InDelta(t, net.ValueOutput.Val.Data[0], outs[ValueOutputName].Data[0], 1e-5)
		writeParityFixture(t, model, obs, net.PolicyOutput.Val.Data, net.ValueOutput.Val.Data[0])
	}
}

// writeParityFixture writes the model and one (observation, expected
// output) pair under testdata/, like the other fixtures here, so an
// external runtime (onnxruntime) can confirm the graph is spec-valid and
// computes the same thing - onnxinfer only implements the subset this
// exporter emits.
func writeParityFixture(t *testing.T, model proto.Message, obs, policy []float32, value float32) {
	t.Helper()
	data, err := proto.Marshal(model)
	require.NoError(t, err)
	require.NoError(t, os.MkdirAll("testdata", 0o755))
	require.NoError(t, os.WriteFile(filepath.Join("testdata", "actorcritic_feedforward_slot_encoder.onnx"), data, 0o644))
	expected, err := json.Marshal(map[string]any{"observation": obs, "policy": policy, "value": value})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join("testdata", "actorcritic_feedforward_slot_encoder.expected.json"), expected, 0o644))
}

func TestExportRecurrentWithSlotEncodersMatchesInferenceNetwork(t *testing.T) {
	layout, obsSize := encoderTestLayout()
	rng := rand.New(rand.NewPCG(3, 4))
	params, err := actorcritic.NewRecurrentParamsWithLayout(rng, layout, obsSize, 5, 4, 2)
	require.NoError(t, err)
	for _, trunk := range []*actorcritic.Params{params.PolicyTrunk, params.ValueTrunk} {
		trunk.Encoders[0].B1.FillRand(rng, -0.5, 0.5)
		trunk.Encoders[0].B2.FillRand(rng, 0, 0.5)
	}

	net, err := actorcritic.NewRecurrentInferenceNetwork(params)
	require.NoError(t, err)
	model, err := ExportRecurrent(params, "test-env:v1")
	require.NoError(t, err)

	hidden := params.HiddenSize()
	state := func() []float32 {
		s := make([]float32, hidden)
		for i := range s {
			s[i] = rng.Float32() - 0.5
		}
		return s
	}
	for _, obs := range encoderTestObservations(rng, obsSize) {
		ph, pc, vh, vc := state(), state(), state(), state()
		copy(net.Input.Val.Data, obs)
		copy(net.PolicyHPrevIn.Val.Data, ph)
		copy(net.PolicyCPrevIn.Val.Data, pc)
		copy(net.ValueHPrevIn.Val.Data, vh)
		copy(net.ValueCPrevIn.Val.Data, vc)
		net.Graph.Forward()
		tensor := func(d []float32) *onnxinfer.Tensor {
			return &onnxinfer.Tensor{Dims: []int64{1, int64(len(d))}, Data: d}
		}
		outs := runModel(t, model, map[string]*onnxinfer.Tensor{
			ObservationInputName:       tensor(obs),
			PolicyHiddenStateInputName: tensor(ph), PolicyCellStateInputName: tensor(pc),
			ValueHiddenStateInputName: tensor(vh), ValueCellStateInputName: tensor(vc),
		})
		assert.InDeltaSlice(t, net.PolicyOutput.Val.Data, outs[PolicyOutputName].Data, 1e-5)
		assert.InDelta(t, net.ValueOutput.Val.Data[0], outs[ValueOutputName].Data[0], 1e-5)
	}
}
