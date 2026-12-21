package actorcritic

import (
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestGrowRecurrentInputSizeWithZeroPaddedInputPreservesTheFunctionExactly
// is GrowRecurrentInputSize's central claim: for every existing input
// pattern, extended with zeros in the new trailing positions (exactly
// what hierarchical.augmentObservation always produces for an existing
// subgoal's own one-hot bit once NumSubgoals grows), the grown network
// computes bit-for-bit the same policy/value output as the original —
// across a multi-step sequence, so a clone-consistency bug that only
// shows up once hPrev/cPrev carry a nonzero value would still be caught.
func TestGrowRecurrentInputSizeWithZeroPaddedInputPreservesTheFunctionExactly(t *testing.T) {
	rng := rand.New(rand.NewPCG(101, 102))
	inputSize, hiddenSize, outputSize := 8, 6, 4
	rp := NewRecurrentParams(rng, inputSize, hiddenSize, outputSize, 2)

	const addCols = 3
	grown, err := GrowRecurrentInputSize(rp, addCols)
	require.NoError(t, err)
	assert.Equal(t, inputSize+addCols, grown.InputSize())
	assert.Equal(t, hiddenSize, grown.HiddenSize())
	assert.Equal(t, outputSize, grown.OutputSize())

	for trial := range 5 {
		observations := make([]rl.Observation, 6)
		padded := make([]rl.Observation, 6)
		for t := range observations {
			values := randomVector(rng, inputSize)
			observations[t] = rl.Observation{Values: values}
			paddedValues := make([]float32, inputSize+addCols)
			copy(paddedValues, values)
			padded[t] = rl.Observation{Values: paddedValues}
		}

		orig, err := recurrentForwardSequence(rp, observations)
		require.NoError(t, err)
		got, err := recurrentForwardSequence(grown, padded)
		require.NoError(t, err)

		for step := range orig {
			for i := range orig[step].policy {
				assert.Equal(t, orig[step].policy[i], got[step].policy[i], "trial %d step %d policy[%d]", trial, step, i)
			}
			assert.Equal(t, orig[step].value, got[step].value, "trial %d step %d value", trial, step)
		}
	}
}

func TestGrowRecurrentInputSizeRejectsNonPositiveAddCols(t *testing.T) {
	rng := rand.New(rand.NewPCG(103, 104))
	rp := NewRecurrentParams(rng, 5, 4, 2, 2)

	_, err := GrowRecurrentInputSize(rp, 0)
	assert.Error(t, err, "addCols 0 must be rejected, not silently a no-op")

	_, err = GrowRecurrentInputSize(rp, -1)
	assert.Error(t, err, "negative addCols must be rejected")
}

func TestGrowRecurrentInputSizeDoesNotMutateTheOriginal(t *testing.T) {
	rng := rand.New(rand.NewPCG(105, 106))
	rp := NewRecurrentParams(rng, 5, 4, 2, 2)
	beforeW0 := cloneMatrix(rp.PolicyTrunk.Hidden[0].W)
	beforeLSTM := cloneMatrix(rp.PolicyLSTM.WxF)

	_, err := GrowRecurrentInputSize(rp, 3)
	require.NoError(t, err)

	assert.Equal(t, beforeW0.Data, rp.PolicyTrunk.Hidden[0].W.Data)
	assert.Equal(t, beforeLSTM.Data, rp.PolicyLSTM.WxF.Data)
	assert.Equal(t, 5, rp.InputSize(), "the original must keep its original input size")
}

// TestGrowRecurrentPolicyHeadLeavesOldCategoriesWeightsUnchanged is
// GrowRecurrentPolicyHead's central claim. It checks the weights/bias
// directly, not the post-softmax policy output, because adding real
// probability mass to new categories necessarily shifts the softmax's
// normalization over the old ones — see the function's own doc comment.
// Identical old-category Wpi rows/Bpi entries is the actual guarantee;
// identical hidden-state propagation (HOut/COut, untouched by the head)
// and an untouched value branch are also checked end-to-end since both
// really are exactly preserved.
func TestGrowRecurrentPolicyHeadLeavesOldCategoriesWeightsUnchanged(t *testing.T) {
	rng := rand.New(rand.NewPCG(107, 108))
	inputSize, hiddenSize, outputSize := 7, 5, 3
	rp := NewRecurrentParams(rng, inputSize, hiddenSize, outputSize, 2)

	const addOutputs = 2
	grown, err := GrowRecurrentPolicyHead(rp, addOutputs, rand.New(rand.NewPCG(109, 110)))
	require.NoError(t, err)
	require.Equal(t, outputSize+addOutputs, grown.OutputSize())
	assert.Equal(t, inputSize, grown.InputSize())
	assert.Equal(t, hiddenSize, grown.HiddenSize())
	assert.Equal(t, grown.PolicyTrunk.Wpi.Rows, grown.ValueTrunk.Wpi.Rows,
		"ValueTrunk.Wpi must grow in lockstep with PolicyTrunk.Wpi — the checkpoint format stores one shared OutputSize for both (see toRecurrentNetworkData), even though the value branch's own Wpi is otherwise unused")

	oldWpiLen := outputSize * hiddenSize
	assert.Equal(t, rp.PolicyTrunk.Wpi.Data, grown.PolicyTrunk.Wpi.Data[:oldWpiLen], "old categories' own Wpi rows must be byte-identical")
	assert.Equal(t, rp.PolicyTrunk.Bpi.Data, grown.PolicyTrunk.Bpi.Data[:outputSize], "old categories' own Bpi entries must be byte-identical")

	observations := make([]rl.Observation, 5)
	for t := range observations {
		observations[t] = rl.Observation{Values: randomVector(rng, inputSize)}
	}

	orig, err := recurrentForwardSequence(rp, observations)
	require.NoError(t, err)
	got, err := recurrentForwardSequence(grown, observations)
	require.NoError(t, err)

	for step := range orig {
		assert.Equal(t, orig[step].value, got[step].value, "the value branch is untouched, so its output must be identical")
	}
}

func TestGrowRecurrentPolicyHeadRejectsNonPositiveAddOutputs(t *testing.T) {
	rng := rand.New(rand.NewPCG(111, 112))
	rp := NewRecurrentParams(rng, 5, 4, 2, 2)

	_, err := GrowRecurrentPolicyHead(rp, 0, rng)
	assert.Error(t, err, "addOutputs 0 must be rejected, not silently a no-op")

	_, err = GrowRecurrentPolicyHead(rp, -1, rng)
	assert.Error(t, err, "negative addOutputs must be rejected")
}

func TestGrowRecurrentPolicyHeadDoesNotMutateTheOriginal(t *testing.T) {
	rng := rand.New(rand.NewPCG(113, 114))
	rp := NewRecurrentParams(rng, 5, 4, 2, 2)
	beforeWpi := cloneMatrix(rp.PolicyTrunk.Wpi)

	_, err := GrowRecurrentPolicyHead(rp, 2, rand.New(rand.NewPCG(115, 116)))
	require.NoError(t, err)

	assert.Equal(t, beforeWpi.Data, rp.PolicyTrunk.Wpi.Data)
	assert.Equal(t, 2, rp.OutputSize(), "the original must keep its original output size")
}
