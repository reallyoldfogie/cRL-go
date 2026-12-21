package actorcritic

import (
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// recurrentForwardSequence runs net through a sequence of observations,
// threading (h, c) state from one step to the next exactly as
// pkg/ppo/recurrent_rollout.go's own rollout collection does, returning
// every step's policy/value output — so a multi-step test can catch a
// clone-consistency bug that a single forward pass (where every hPrev/
// cPrev starts at zero regardless) would miss.
func recurrentForwardSequence(params *RecurrentParams, observations []rl.Observation) ([]forwardResult, error) {
	net, err := NewRecurrentInferenceNetwork(params)
	if err != nil {
		return nil, err
	}

	results := make([]forwardResult, len(observations))
	for t, obs := range observations {
		copy(net.Input.Val.Data, obs.Values)
		net.Graph.Forward()

		policy := make([]float32, len(net.PolicyOutput.Val.Data))
		copy(policy, net.PolicyOutput.Val.Data)
		results[t] = forwardResult{policy: policy, value: net.ValueOutput.Val.Data[0]}

		copy(net.PolicyHPrevIn.Val.Data, net.PolicyHOut.Val.Data)
		copy(net.PolicyCPrevIn.Val.Data, net.PolicyCOut.Val.Data)
		copy(net.ValueHPrevIn.Val.Data, net.ValueHOut.Val.Data)
		copy(net.ValueCPrevIn.Val.Data, net.ValueCOut.Val.Data)
	}
	return results, nil
}

// TestNet2WiderRecurrentNetWithZeroNoisePreservesTheFunctionExactly is
// Net2WiderRecurrentNet's central claim, mirroring
// TestNet2WiderNetWithZeroNoisePreservesTheFunctionExactly but across a
// multi-step sequence, so a bug that only shows up once hPrev/cPrev
// carry a cloned, nonzero value (every step after the first) would
// still be caught.
func TestNet2WiderRecurrentNetWithZeroNoisePreservesTheFunctionExactly(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	inputSize, hiddenSize, outputSize := 9, 6, 3
	rp := NewRecurrentParams(rng, inputSize, hiddenSize, outputSize, 2)

	wide, err := Net2WiderRecurrentNet(rp, 10, 0, rand.New(rand.NewPCG(13, 14)))
	require.NoError(t, err)
	require.Equal(t, 10, wide.HiddenSize())
	assert.Equal(t, inputSize, wide.InputSize())
	assert.Equal(t, outputSize, wide.OutputSize())

	for trial := 0; trial < 5; trial++ {
		observations := make([]rl.Observation, 6)
		for t := range observations {
			observations[t] = rl.Observation{Values: randomVector(rng, inputSize)}
		}

		orig, err := recurrentForwardSequence(rp, observations)
		require.NoError(t, err)
		got, err := recurrentForwardSequence(wide, observations)
		require.NoError(t, err)

		for step := range orig {
			for i := range orig[step].policy {
				assert.InDelta(t, orig[step].policy[i], got[step].policy[i], 1e-4, "trial %d step %d policy[%d]", trial, step, i)
			}
			assert.InDelta(t, orig[step].value, got[step].value, 1e-4, "trial %d step %d value", trial, step)
		}
	}
}

func TestNet2WiderRecurrentNetRejectsShrinkingOrEqualSize(t *testing.T) {
	rng := rand.New(rand.NewPCG(15, 16))
	rp := NewRecurrentParams(rng, 5, 8, 2, 2)

	_, err := Net2WiderRecurrentNet(rp, 8, 0, rng)
	assert.Error(t, err, "equal size must be rejected, not silently a no-op")

	_, err = Net2WiderRecurrentNet(rp, 4, 0, rng)
	assert.Error(t, err, "shrinking must be rejected")
}

// TestNet2WiderRecurrentNetDoesNotMutateTheOriginal mirrors
// TestNet2WiderNetDoesNotMutateTheOriginal for the recurrent transform.
func TestNet2WiderRecurrentNetDoesNotMutateTheOriginal(t *testing.T) {
	rng := rand.New(rand.NewPCG(17, 18))
	rp := NewRecurrentParams(rng, 5, 8, 2, 2)
	beforePolicyWxF := cloneMatrix(rp.PolicyLSTM.WxF)
	beforeValueWhG := cloneMatrix(rp.ValueLSTM.WhG)

	_, err := Net2WiderRecurrentNet(rp, 12, 0.1, rand.New(rand.NewPCG(19, 20)))
	require.NoError(t, err)

	assert.Equal(t, beforePolicyWxF.Data, rp.PolicyLSTM.WxF.Data)
	assert.Equal(t, beforeValueWhG.Data, rp.ValueLSTM.WhG.Data)
	assert.Equal(t, 8, rp.HiddenSize(), "the original must keep its original hidden size")
}

// TestNet2DeeperRecurrentNetPreservesTheFunctionExactly mirrors
// TestNet2DeeperNetPreservesTheFunctionExactly across a multi-step
// sequence (see recurrentForwardSequence's own doc comment for why).
func TestNet2DeeperRecurrentNetPreservesTheFunctionExactly(t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 22))
	inputSize, hiddenSize, outputSize := 7, 5, 3
	rp := NewRecurrentParams(rng, inputSize, hiddenSize, outputSize, 3)

	for atDepth := 1; atDepth <= rp.NumHiddenLayers(); atDepth++ {
		deeper, err := Net2DeeperRecurrentNet(rp, atDepth)
		require.NoError(t, err)
		require.Equal(t, rp.NumHiddenLayers()+1, deeper.NumHiddenLayers())

		observations := make([]rl.Observation, 5)
		for t := range observations {
			observations[t] = rl.Observation{Values: randomVector(rng, inputSize)}
		}

		orig, err := recurrentForwardSequence(rp, observations)
		require.NoError(t, err)
		got, err := recurrentForwardSequence(deeper, observations)
		require.NoError(t, err)

		for step := range orig {
			for i := range orig[step].policy {
				assert.InDelta(t, orig[step].policy[i], got[step].policy[i], 1e-5, "atDepth=%d step %d policy[%d]", atDepth, step, i)
			}
			assert.InDelta(t, orig[step].value, got[step].value, 1e-5, "atDepth=%d step %d value", atDepth, step)
		}
	}
}

func TestNet2DeeperRecurrentNetRejectsOutOfRangeDepth(t *testing.T) {
	rng := rand.New(rand.NewPCG(23, 24))
	rp := NewRecurrentParams(rng, 5, 4, 2, 2)

	_, err := Net2DeeperRecurrentNet(rp, 0)
	assert.Error(t, err, "depth 0 (before Hidden[0], not after a ReLU) must be rejected")

	_, err = Net2DeeperRecurrentNet(rp, 3)
	assert.Error(t, err, "depth beyond the current number of hidden layers must be rejected")
}

// TestNet2DeeperRecurrentNetDoesNotMutateTheOriginal mirrors
// TestNet2DeeperNetDoesNotMutateTheOriginal for the recurrent transform.
func TestNet2DeeperRecurrentNetDoesNotMutateTheOriginal(t *testing.T) {
	rng := rand.New(rand.NewPCG(25, 26))
	rp := NewRecurrentParams(rng, 5, 4, 2, 2)

	_, err := Net2DeeperRecurrentNet(rp, 1)
	require.NoError(t, err)

	assert.Equal(t, 2, rp.NumHiddenLayers(), "the original must keep its original depth")
}
