package hierarchical

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testHierarchicalRecurrentParams(rng *rand.Rand, cfg Config, obsSize, actionSpace int) (*actorcritic.RecurrentParams, map[Subgoal]*actorcritic.RecurrentParams) {
	metaParams := actorcritic.NewRecurrentParams(rng, obsSize, cfg.MetaHiddenSize, cfg.NumSubgoals, 2)
	subParams := make(map[Subgoal]*actorcritic.RecurrentParams, cfg.NumSubgoals)
	for i := range cfg.NumSubgoals {
		subParams[Subgoal(i)] = actorcritic.NewRecurrentParams(rng, obsSize+cfg.NumSubgoals, cfg.SubHiddenSize, actionSpace, 2)
	}
	return metaParams, subParams
}

// TestCollectHierarchicalRecurrentTrajectoryAccruesMetaRewardAcrossInterval
// mirrors TestCollectHierarchicalTrajectoryAccruesMetaRewardAcrossInterval
// exactly, against the recurrent collector, confirming the decision
// structure itself (interval boundaries, reward accrual, the trailing
// partial interval) is unchanged by recurrence.
func TestCollectHierarchicalRecurrentTrajectoryAccruesMetaRewardAcrossInterval(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	cfg := Config{NumSubgoals: 2, SubgoalInterval: 3, MetaHiddenSize: 4, SubHiddenSize: 4, MetaLearningRate: 0.01, SubLearningRate: 0.01}
	metaParams, subParams := testHierarchicalRecurrentParams(rng, cfg, 2, 2)

	envFactory := reinforce.EnvFactory(func(rng *rand.Rand) (rl.Environment, error) {
		return &scriptedRewardEnv{}, nil
	})

	rollout, err := collectHierarchicalRecurrentTrajectory(context.Background(), metaParams, subParams, cfg, envFactory, 7, rng)
	require.NoError(t, err)

	require.Len(t, rollout.MetaRollout.Episode.Transitions, 3)
	assert.Equal(t, float32(1+2+3), rollout.MetaRollout.Episode.Transitions[0].Reward)
	assert.Equal(t, float32(4+5+6), rollout.MetaRollout.Episode.Transitions[1].Reward)
	assert.Equal(t, float32(7), rollout.MetaRollout.Episode.Transitions[2].Reward, "the final partial interval (episodeLen exhausted before a full SubgoalInterval) must still be recorded")

	for i, transition := range rollout.MetaRollout.Episode.Transitions {
		assert.False(t, transition.Done, "transition %d: episodeLen exhaustion is not an environment Done", i)
	}

	require.Len(t, rollout.MetaRollout.HPrevs, 3, "HPrevs must be index-aligned with the meta episode's transitions")
	require.Len(t, rollout.MetaRollout.CPrevs, 3)

	totalSubSteps := 0
	for _, segments := range rollout.SubRollouts {
		for _, segment := range segments {
			totalSubSteps += len(segment.Episode.Transitions)
			assert.Len(t, segment.HPrevs, len(segment.Episode.Transitions), "HPrevs must be index-aligned with each segment's own transitions")
			assert.Len(t, segment.CPrevs, len(segment.Episode.Transitions))
		}
	}
	assert.Equal(t, 7, totalSubSteps, "every step must be recorded in exactly one sub-policy segment")
}

// TestCollectHierarchicalRecurrentTrajectoryClosesIntervalOnEnvDone
// mirrors TestCollectHierarchicalTrajectoryClosesIntervalOnEnvDone.
func TestCollectHierarchicalRecurrentTrajectoryClosesIntervalOnEnvDone(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	cfg := Config{NumSubgoals: 2, SubgoalInterval: 5, MetaHiddenSize: 4, SubHiddenSize: 4, MetaLearningRate: 0.01, SubLearningRate: 0.01}
	metaParams, subParams := testHierarchicalRecurrentParams(rng, cfg, 2, 2)

	envFactory := reinforce.EnvFactory(func(rng *rand.Rand) (rl.Environment, error) {
		return &doneAfterStepEnv{doneAt: 2}, nil
	})

	rollout, err := collectHierarchicalRecurrentTrajectory(context.Background(), metaParams, subParams, cfg, envFactory, 10, rng)
	require.NoError(t, err)

	require.Len(t, rollout.MetaRollout.Episode.Transitions, 1)
	assert.Equal(t, float32(1+2), rollout.MetaRollout.Episode.Transitions[0].Reward)
	assert.True(t, rollout.MetaRollout.Episode.Transitions[0].Done)
}

// TestCollectHierarchicalRecurrentTrajectoryRecordsMetaProbabilities
// mirrors TestCollectHierarchicalTrajectoryRecordsMetaProbabilities.
func TestCollectHierarchicalRecurrentTrajectoryRecordsMetaProbabilities(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	cfg := Config{NumSubgoals: 3, SubgoalInterval: 3, MetaHiddenSize: 4, SubHiddenSize: 4, MetaLearningRate: 0.01, SubLearningRate: 0.01}
	metaParams, subParams := testHierarchicalRecurrentParams(rng, cfg, 2, 2)

	envFactory := reinforce.EnvFactory(func(rng *rand.Rand) (rl.Environment, error) {
		return &scriptedRewardEnv{}, nil
	})

	rollout, err := collectHierarchicalRecurrentTrajectory(context.Background(), metaParams, subParams, cfg, envFactory, 7, rng)
	require.NoError(t, err)

	require.Len(t, rollout.MetaRollout.Episode.Transitions, 3, "one entry per meta-decision, including the final partial interval")
	require.Len(t, rollout.MetaProbabilities, len(rollout.MetaRollout.Episode.Transitions))

	for i, probabilities := range rollout.MetaProbabilities {
		require.Len(t, probabilities, cfg.NumSubgoals, "meta-decision %d", i)

		var sum float32
		for _, p := range probabilities {
			sum += p
		}
		assert.InDelta(t, 1.0, sum, 1e-4, "meta-decision %d: distribution must sum to 1", i)

		sampledAction := rollout.MetaRollout.Episode.Transitions[i].Action
		wantProbability := float32(math.Exp(float64(rollout.MetaRollout.LogProbs[i])))
		assert.InDelta(t, wantProbability, probabilities[sampledAction], 1e-4,
			"meta-decision %d: recorded distribution at the sampled action must agree with the existing scalar LogProb", i)
	}
}

// TestCollectHierarchicalRecurrentTrajectoryPersistsSubPolicyStateAcrossReactivation
// is this document's (docs/plans/21-hierarchical-recurrence-and-configurable-depth.md,
// Part B) central new behavior: a sub-policy's LSTM state must persist
// across reactivations within one episode, rather than resetting to zero
// each time the meta-controller reselects it. Using NumSubgoals=1 forces
// the meta-controller to reselect the very same subgoal at every
// decision (there is no other index to sample), guaranteeing multiple
// segments for it within one episode without needing to control
// sampling directly.
//
// The check is exact, not just "nonzero": segment 1's recorded incoming
// state must equal precisely what an independent replay of segment 0's
// own recorded observations — run from a fresh, zero-state
// actorcritic.RecurrentInferenceNetwork over the exact same subParams —
// produces as its own final state. If reactivation instead reset state
// to zero, segment 1's incoming state would be the zero vector, not this
// replay's result.
func TestCollectHierarchicalRecurrentTrajectoryPersistsSubPolicyStateAcrossReactivation(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	cfg := Config{NumSubgoals: 1, SubgoalInterval: 3, MetaHiddenSize: 4, SubHiddenSize: 4, MetaLearningRate: 0.01, SubLearningRate: 0.01}
	metaParams, subParams := testHierarchicalRecurrentParams(rng, cfg, 2, 2)

	envFactory := reinforce.EnvFactory(func(rng *rand.Rand) (rl.Environment, error) {
		return &scriptedRewardEnv{}, nil
	})

	rollout, err := collectHierarchicalRecurrentTrajectory(context.Background(), metaParams, subParams, cfg, envFactory, 7, rng)
	require.NoError(t, err)

	segments := rollout.SubRollouts[Subgoal(0)]
	require.Len(t, segments, 3, "one segment per meta-decision interval, since NumSubgoals=1 forces the same subgoal every time")

	for _, v := range segments[0].HPrevs[0] {
		assert.Zero(t, v, "the first segment's incoming state must be zero (episode start)")
	}
	for _, v := range segments[0].CPrevs[0] {
		assert.Zero(t, v, "the first segment's incoming state must be zero (episode start)")
	}

	replay, err := actorcritic.NewRecurrentInferenceNetwork(subParams[Subgoal(0)])
	require.NoError(t, err)
	for _, transition := range segments[0].Episode.Transitions {
		copy(replay.Input.Val.Data, transition.Observation.Values)
		replay.Graph.Forward()
		copy(replay.HPrevIn.Val.Data, replay.HOut.Val.Data)
		copy(replay.CPrevIn.Val.Data, replay.COut.Val.Data)
		copy(replay.ValueHPrevIn.Val.Data, replay.ValueHOut.Val.Data)
		copy(replay.ValueCPrevIn.Val.Data, replay.ValueCOut.Val.Data)
	}

	assert.InDeltaSlice(t, replay.HPrevIn.Val.Data, segments[1].HPrevs[0], 1e-5,
		"segment 1's incoming policy state must equal exactly what replaying segment 0 alone leaves the shared sub-policy network's state at")
	assert.InDeltaSlice(t, replay.CPrevIn.Val.Data, segments[1].CPrevs[0], 1e-5)
	assert.InDeltaSlice(t, replay.ValueHPrevIn.Val.Data, segments[1].ValueHPrevs[0], 1e-5)
	assert.InDeltaSlice(t, replay.ValueCPrevIn.Val.Data, segments[1].ValueCPrevs[0], 1e-5)
}
