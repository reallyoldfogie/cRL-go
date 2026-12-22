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

// maskedHierarchicalEnv mirrors pkg/ppo's identically-shaped maskedEnv
// test double exactly (action_mask_test.go): always reports action
// index 1 illegal, ends its episode after exactly 3 steps. Used here to
// confirm pkg/hierarchical's own masking support - added 2026-12-21
// after discovering neither Trainer/RecurrentTrainer's rollout
// collection, minibatch replay, nor Actor/RecurrentActor's live
// inference ever consulted rl.ActionMasker at all (every call site
// hardcoded a nil mask) - mirrors docs/plans/19-training-time-action-masking.md's
// pkg/ppo work, just applied to pkg/hierarchical's separate, duplicated
// rollout/training code instead.
type maskedHierarchicalEnv struct {
	steps int
}

func (e *maskedHierarchicalEnv) Reset(ctx context.Context) (rl.Observation, error) {
	e.steps = 0
	return rl.Observation{Values: []float32{0, 0}}, nil
}

func (e *maskedHierarchicalEnv) Step(ctx context.Context, action rl.Action) (rl.StepResult, error) {
	e.steps++
	return rl.StepResult{
		Observation: rl.Observation{Values: []float32{0, 0}},
		Reward:      1,
		Done:        e.steps >= 3,
	}, nil
}

func (*maskedHierarchicalEnv) ObservationSize() int { return 2 }
func (*maskedHierarchicalEnv) ActionSpace() int     { return 3 }
func (*maskedHierarchicalEnv) ActionMask() []bool   { return []bool{true, false, true} }

// TestActorRespectsSubPolicyActionMask confirms Actor.ActWithInfo never
// samples a masked-out action for the sub-policy's primitive-action
// choice, exercising the live-inference half of the fix (actor.go).
func TestActorRespectsSubPolicyActionMask(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	const numSubgoals = 2
	const obsSize = 2
	const actionSpace = 3

	metaParams := actorcritic.NewParams(rng, obsSize, 4, numSubgoals, 2)
	subParams := make(map[Subgoal]*actorcritic.Params, numSubgoals)
	for i := range numSubgoals {
		subParams[Subgoal(i)] = actorcritic.NewParams(rng, obsSize+numSubgoals, 4, actionSpace, 2)
	}

	actor, err := NewActor(metaParams, subParams, 1)
	require.NoError(t, err)

	mask := []bool{true, false, true}
	obs := rl.Observation{Values: []float32{0, 0}}
	for range 50 {
		decision, err := actor.ActWithInfo(obs, mask, rng)
		require.NoError(t, err)
		assert.NotEqual(t, rl.Action(1), decision.SubDecision.Action, "masked sub-policy action must never be sampled")
	}
}

// TestRecurrentActorRespectsSubPolicyActionMask mirrors
// TestActorRespectsSubPolicyActionMask for RecurrentActor
// (recurrent_actor.go).
func TestRecurrentActorRespectsSubPolicyActionMask(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	const numSubgoals = 2
	const obsSize = 2
	const actionSpace = 3

	metaParams := actorcritic.NewRecurrentParams(rng, obsSize, 4, numSubgoals, 2)
	subParams := make(map[Subgoal]*actorcritic.RecurrentParams, numSubgoals)
	for i := range numSubgoals {
		subParams[Subgoal(i)] = actorcritic.NewRecurrentParams(rng, obsSize+numSubgoals, 4, actionSpace, 2)
	}

	actor, err := NewRecurrentActor(metaParams, subParams, 1)
	require.NoError(t, err)

	mask := []bool{true, false, true}
	obs := rl.Observation{Values: []float32{0, 0}}
	for range 50 {
		decision, err := actor.ActWithInfo(obs, mask, rng)
		require.NoError(t, err)
		assert.NotEqual(t, rl.Action(1), decision.SubDecision.Action, "masked sub-policy action must never be sampled")
	}
}

// TestActionMaskWiredThroughTrainingWithoutNaN mirrors pkg/ppo's
// identically-named test: confirms a full RunEpoch against an
// ActionMasker environment completes cleanly, exercising both the
// rollout-sampling side (collectHierarchicalTrajectoryFromEnv) and the
// minibatch-replay side (trainOnMinibatch's network.SetInput(...,
// step.Mask)) of the non-recurrent Trainer's wiring.
func TestActionMaskWiredThroughTrainingWithoutNaN(t *testing.T) {
	settings := smallTestSettings()
	settings.RolloutSize = 4
	settings.EpisodeLen = 3
	settings.MinibatchSize = 4
	cfg := smallTestConfig()

	factory := func(rng *rand.Rand) (rl.Environment, error) {
		return &maskedHierarchicalEnv{}, nil
	}

	trainer, err := New(settings, cfg, reinforce.EnvFactory(factory), nil)
	require.NoError(t, err)

	stats, err := trainer.RunEpoch(context.Background(), 0)
	require.NoError(t, err)
	assert.False(t, math.IsNaN(float64(stats.AverageReturn)))
}

// TestRecurrentActionMaskWiredThroughTrainingWithoutNaN mirrors
// TestActionMaskWiredThroughTrainingWithoutNaN for RecurrentTrainer,
// whose chunk-based minibatch replay reuses ppo.ChunkRollout/
// RecurrentTrainingStep.Mask directly (already mask-aware) rather than
// a hierarchical-private duplicate - this test exists mainly to confirm
// the rollout-collection fix (recurrent_rollout.go) feeds that existing
// machinery a real mask instead of the previously-hardcoded nil.
func TestRecurrentActionMaskWiredThroughTrainingWithoutNaN(t *testing.T) {
	settings := smallTestSettings()
	settings.RolloutSize = 4
	settings.EpisodeLen = 3
	settings.MinibatchSize = 4
	cfg := smallRecurrentTestConfig()

	factory := func(rng *rand.Rand) (rl.Environment, error) {
		return &maskedHierarchicalEnv{}, nil
	}

	trainer, err := NewRecurrent(settings, cfg, reinforce.EnvFactory(factory), nil)
	require.NoError(t, err)

	stats, err := trainer.RunEpoch(context.Background(), 0)
	require.NoError(t, err)
	assert.False(t, math.IsNaN(float64(stats.AverageReturn)))
}
