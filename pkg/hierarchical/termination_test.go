package hierarchical

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// terminatingEnv implements rl.SubgoalTerminator, reporting that the
// active subgoal terminated on the steps listed in terminateAt (1-based
// step counts). It never reports Done.
type terminatingEnv struct {
	step        int
	terminateAt map[int]bool
}

func (e *terminatingEnv) Reset(ctx context.Context) (rl.Observation, error) {
	e.step = 0
	return rl.Observation{Values: []float32{0, 0}}, nil
}

func (e *terminatingEnv) Step(ctx context.Context, action rl.Action) (rl.StepResult, error) {
	e.step++
	return rl.StepResult{Observation: rl.Observation{Values: []float32{float32(e.step), 0}}, Reward: 1}, nil
}

func (*terminatingEnv) ObservationSize() int { return 2 }
func (*terminatingEnv) ActionSpace() int     { return 2 }

func (e *terminatingEnv) SubgoalTermination() string {
	if e.terminateAt[e.step] {
		return "done"
	}
	return ""
}

// wantSegmentLengths is, for a 9-step episode with SubgoalInterval 4
// and termination reported after steps 2 and 3: a decision at 0, a
// re-decision after step 2 (termination), after step 3 (termination),
// after step 7 (the 4-step cap), then a trailing partial segment of 2.
var wantSegmentLengths = []int{2, 1, 4, 2}

func terminationTestConfig() Config {
	return Config{NumSubgoals: 2, SubgoalInterval: 4, MetaHiddenSize: 4, SubHiddenSize: 4, MetaLearningRate: 0.01, SubLearningRate: 0.01}
}

func newTerminatingEnvFactory() reinforce.EnvFactory {
	return reinforce.EnvFactory(func(*rand.Rand) (rl.Environment, error) {
		return &terminatingEnv{terminateAt: map[int]bool{2: true, 3: true}}, nil
	})
}

// metaIntervalLengths recovers each meta-decision interval's length from
// the meta transitions' recorded observations (Step's observation is
// {step, 0}, so a meta transition's first value is the step its decision
// was made at).
func metaIntervalLengths(t *testing.T, metaTransitions []rl.Transition, episodeLen int) []int {
	t.Helper()
	var lengths []int
	for i, tr := range metaTransitions {
		start := int(tr.Observation.Values[0])
		end := episodeLen
		if i+1 < len(metaTransitions) {
			end = int(metaTransitions[i+1].Observation.Values[0])
		}
		lengths = append(lengths, end-start)
	}
	return lengths
}

func TestCollectHierarchicalTrajectoryReDecidesOnTermination(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	cfg := terminationTestConfig()
	metaParams, subParams := testHierarchicalParams(rng, cfg, 2, 2)
	rollout, err := collectHierarchicalTrajectory(context.Background(), metaParams, subParams, cfg, newTerminatingEnvFactory(), 9, rng)
	require.NoError(t, err)
	assert.Equal(t, wantSegmentLengths, metaIntervalLengths(t, rollout.MetaRollout.Episode.Transitions, 9))
}

func TestCollectHierarchicalRecurrentTrajectoryReDecidesOnTermination(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	cfg := terminationTestConfig()
	metaParams, subParams := testHierarchicalRecurrentParams(rng, cfg, 2, 2)
	rollout, err := collectHierarchicalRecurrentTrajectory(context.Background(), metaParams, subParams, cfg, newTerminatingEnvFactory(), 9, rng)
	require.NoError(t, err)
	assert.Equal(t, wantSegmentLengths, metaIntervalLengths(t, rollout.MetaRollout.Episode.Transitions, 9))
}

// subgoalTerminatedActor is the method both live-inference actors share.
type subgoalTerminatedActor interface {
	ActWithInfo(obs rl.Observation, mask []bool, rng *rand.Rand) (Decision, error)
	SubgoalTerminated()
}

func checkSubgoalTerminatedForcesDecision(t *testing.T, actor subgoalTerminatedActor) {
	t.Helper()
	obs := rl.Observation{Values: make([]float32, testActorObsSize)}
	rng := rand.New(rand.NewPCG(10, 20))
	act := func() Decision {
		d, err := actor.ActWithInfo(obs, nil, rng)
		require.NoError(t, err)
		return d
	}
	require.True(t, act().MetaDecisionMade, "first call decides")
	require.False(t, act().MetaDecisionMade, "second call is mid-interval")
	actor.SubgoalTerminated()
	require.True(t, act().MetaDecisionMade, "the call after SubgoalTerminated must re-decide")
	// The interval restarts from that decision.
	for i := 1; i < testActorSubgoalInterval; i++ {
		require.False(t, act().MetaDecisionMade, "call %d after the re-decision is mid-interval", i)
	}
	require.True(t, act().MetaDecisionMade, "a full interval after the re-decision decides again")
}

func TestActorSubgoalTerminatedForcesFreshMetaDecision(t *testing.T) {
	checkSubgoalTerminatedForcesDecision(t, newTestActor(t, 3))
}

func TestRecurrentActorSubgoalTerminatedForcesFreshMetaDecision(t *testing.T) {
	checkSubgoalTerminatedForcesDecision(t, newTestRecurrentActor(t, 3))
}

// activationActor is the method both live-inference actors share.
type activationActor interface {
	ActWithActivation(obs rl.Observation, mask []bool, rng *rand.Rand, activate ActivationFunc) (Decision, error)
}

func checkActWithActivation(t *testing.T, actor activationActor) {
	t.Helper()
	obs := rl.Observation{Values: make([]float32, testActorObsSize)}
	rng := rand.New(rand.NewPCG(10, 20))
	// Only the last action is legal in the replacement mask, so a
	// sub-decision that honors it proves the replacement took effect.
	onlyLast := make([]bool, testActorActionSpace)
	onlyLast[testActorActionSpace-1] = true

	var calls []Subgoal
	activate := func(subgoal Subgoal) (rl.Observation, []bool, bool, error) {
		calls = append(calls, subgoal)
		return obs, onlyLast, true, nil
	}
	for step := range testActorSubgoalInterval * 2 {
		d, err := actor.ActWithActivation(obs, nil, rng, activate)
		require.NoError(t, err)
		if d.MetaDecisionMade {
			require.NotEmpty(t, calls)
			assert.Equal(t, d.ActiveSubgoal, calls[len(calls)-1], "step %d: hook gets the chosen subgoal", step)
			assert.Equal(t, rl.Action(testActorActionSpace-1), d.SubDecision.Action, "step %d: the sub-policy must act under the replacement mask", step)
		}
	}
	assert.Len(t, calls, 2, "the hook runs once per meta-decision, not per step")

	_, err := actor.ActWithActivation(obs, nil, rng, func(Subgoal) (rl.Observation, []bool, bool, error) {
		return rl.Observation{}, nil, false, assert.AnError
	})
	require.ErrorIs(t, err, assert.AnError, "a hook error aborts the call")
}

func TestActorActWithActivation(t *testing.T) {
	checkActWithActivation(t, newTestActor(t, 4))
}

func TestRecurrentActorActWithActivation(t *testing.T) {
	checkActWithActivation(t, newTestRecurrentActor(t, 4))
}
