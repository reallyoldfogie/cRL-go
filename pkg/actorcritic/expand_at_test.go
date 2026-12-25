package actorcritic

import (
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func policyOutput(t *testing.T, p *Params, obs []float32) []float32 {
	t.Helper()
	net, err := NewInferenceNetwork(p)
	require.NoError(t, err)
	copy(net.Input.Val.Data, obs)
	net.Graph.Forward()
	return append([]float32(nil), net.PolicyOutput.Val.Data...)
}

// insertAt returns obs with values inserted at index at.
func insertAt(obs []float32, at int, values ...float32) []float32 {
	out := append([]float32(nil), obs[:at]...)
	out = append(out, values...)
	return append(out, obs[at:]...)
}

// TestExpandParamsAtPreservesTheFunction: inserting features anywhere
// outside a slot block - before it (the block moves), between it and
// trailing features (a hierarchical sub-policy's one-hot), or at the end -
// leaves the network's output unchanged whatever the new features hold.
func TestExpandParamsAtPreservesTheFunction(t *testing.T) {
	layout, obsSize := testSlotLayout() // 3 plain, block at 3..22, 2 plain
	for _, at := range []int{0, 2, 3, obsSize - 2, obsSize - 1, obsSize} {
		p, err := NewParamsWithLayout(rand.New(rand.NewPCG(4, uint64(at))), layout, obsSize, 8, 4, 2)
		require.NoError(t, err)
		p.Encoders[0].B1.Fill(0.5) // live encoder units
		obs := make([]float32, obsSize)
		for i := range obs {
			obs[i] = float32(i%5)*0.2 - 0.3
		}
		setRecord(obs, 1, []float32{1, 0.4, -0.2, 0.9, 0})

		expanded, err := ExpandParamsAt(p, at, 2, 4)
		require.NoError(t, err, "insert at %d", at)
		require.Equal(t, obsSize+2, expanded.InputSize())
		wantOffset := 3
		if at <= 3 {
			wantOffset = 5
		}
		assert.Equal(t, wantOffset, expanded.Encoders[0].Block.Offset, "insert at %d", at)
		assert.Equal(t, 3, p.Encoders[0].Block.Offset, "the original must not change")

		got := policyOutput(t, expanded, insertAt(obs, at, 0.77, -1.5))
		want := policyOutput(t, p, obs)
		assert.InDeltaSlice(t, want, got, 1e-6, "insert at %d", at)
	}
}

func TestExpandParamsAtRejectsSplittingASlotBlock(t *testing.T) {
	layout, obsSize := testSlotLayout()
	p, err := NewParamsWithLayout(rand.New(rand.NewPCG(1, 1)), layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	_, err = ExpandParamsAt(p, 4, 1, 4)
	assert.ErrorContains(t, err, "split slot block")
	_, err = ExpandParamsAt(p, obsSize+1, 1, 4)
	assert.Error(t, err)
}

func TestExpandRecurrentParamsAtKeepsBothTrunksAligned(t *testing.T) {
	layout, obsSize := testSlotLayout()
	rp, err := NewRecurrentParamsWithLayout(rand.New(rand.NewPCG(2, 2)), layout, obsSize, 8, 4, 2)
	require.NoError(t, err)
	expanded, err := ExpandRecurrentParamsAt(rp, 0, 1, 4)
	require.NoError(t, err)
	for _, trunk := range []*Params{expanded.PolicyTrunk, expanded.ValueTrunk} {
		assert.Equal(t, obsSize+1, trunk.InputSize())
		assert.Equal(t, 4, trunk.Encoders[0].Block.Offset)
	}
	assert.Same(t, expanded.PolicyTrunk, expanded.Trunk)
}
