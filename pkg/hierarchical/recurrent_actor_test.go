package hierarchical

import (
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newTestRecurrentActorParams mirrors newTestActorParams for
// actorcritic.RecurrentParams.
func newTestRecurrentActorParams(seed uint64) (*actorcritic.RecurrentParams, map[Subgoal]*actorcritic.RecurrentParams) {
	rng := rand.New(rand.NewPCG(seed, seed+1))
	meta := actorcritic.NewRecurrentParams(rng, testActorObsSize, 4, testActorNumSubgoals, 2)
	subs := make(map[Subgoal]*actorcritic.RecurrentParams, testActorNumSubgoals)
	for i := range testActorNumSubgoals {
		subs[Subgoal(i)] = actorcritic.NewRecurrentParams(rng, testActorObsSize+testActorNumSubgoals, 4, testActorActionSpace, 2)
	}
	return meta, subs
}

func newTestRecurrentActor(t *testing.T, seed uint64) *RecurrentActor {
	t.Helper()
	meta, subs := newTestRecurrentActorParams(seed)
	actor, err := NewRecurrentActor(meta, subs, testActorSubgoalInterval)
	require.NoError(t, err)
	return actor
}

func TestRecurrentActorMakesMetaDecisionOnFirstCallAndEveryInterval(t *testing.T) {
	actor := newTestRecurrentActor(t, 1)
	obs := rl.Observation{Values: make([]float32, testActorObsSize)}
	rng := rand.New(rand.NewPCG(10, 20))

	for step := range testActorSubgoalInterval * 3 {
		decision, err := actor.ActWithInfo(obs, nil, rng)
		require.NoError(t, err)

		wantMetaDecision := step%testActorSubgoalInterval == 0
		assert.Equal(t, wantMetaDecision, decision.MetaDecisionMade, "step %d", step)
		assert.GreaterOrEqual(t, int(decision.ActiveSubgoal), 0)
		assert.Less(t, int(decision.ActiveSubgoal), testActorNumSubgoals)
		assert.GreaterOrEqual(t, int(decision.SubDecision.Action), 0)
		assert.Less(t, int(decision.SubDecision.Action), testActorActionSpace)
	}
}

func TestRecurrentActorResetForcesFreshMetaDecision(t *testing.T) {
	actor := newTestRecurrentActor(t, 2)
	obs := rl.Observation{Values: make([]float32, testActorObsSize)}
	rng := rand.New(rand.NewPCG(10, 20))

	_, err := actor.ActWithInfo(obs, nil, rng)
	require.NoError(t, err)
	midInterval, err := actor.ActWithInfo(obs, nil, rng)
	require.NoError(t, err)
	require.False(t, midInterval.MetaDecisionMade, "second call within the interval should not re-decide")

	actor.Reset()

	decision, err := actor.ActWithInfo(obs, nil, rng)
	require.NoError(t, err)
	assert.True(t, decision.MetaDecisionMade, "Reset must force a fresh meta-decision on the next call")
}

// TestRecurrentActMatchesActWithInfo mirrors TestActMatchesActWithInfo.
func TestRecurrentActMatchesActWithInfo(t *testing.T) {
	actorForAct := newTestRecurrentActor(t, 3)
	actorForInfo := newTestRecurrentActor(t, 3)
	obs := rl.Observation{Values: make([]float32, testActorObsSize)}

	for step := range testActorSubgoalInterval * 2 {
		action, err := actorForAct.Act(obs, nil, rand.New(rand.NewPCG(uint64(step), uint64(step+1))))
		require.NoError(t, err)

		decision, err := actorForInfo.ActWithInfo(obs, nil, rand.New(rand.NewPCG(uint64(step), uint64(step+1))))
		require.NoError(t, err)

		assert.Equal(t, action, decision.SubDecision.Action)
	}
}

func TestNewRecurrentActorRejectsEmptySubParams(t *testing.T) {
	meta, _ := newTestRecurrentActorParams(4)
	_, err := NewRecurrentActor(meta, map[Subgoal]*actorcritic.RecurrentParams{}, testActorSubgoalInterval)
	assert.Error(t, err)
}

func TestNewRecurrentActorRejectsNonPositiveSubgoalInterval(t *testing.T) {
	meta, subs := newTestRecurrentActorParams(5)
	_, err := NewRecurrentActor(meta, subs, 0)
	assert.Error(t, err)
}

func TestNewRecurrentActorRejectsMissingSubPolicyParams(t *testing.T) {
	meta, subs := newTestRecurrentActorParams(6)
	delete(subs, Subgoal(0))

	_, err := NewRecurrentActor(meta, subs, testActorSubgoalInterval)
	assert.Error(t, err)
}

// TestRecurrentActorResetClearsCarriedSubPolicyState confirms Reset
// clears every sub-policy's (and the meta-controller's) carried (h, c)
// — not just stepsSinceDecision — so a RecurrentActor reused across
// episodes never leaks one episode's final LSTM state into the next
// one's first decision (mirroring
// docs/plans/21-hierarchical-recurrence-and-configurable-depth.md's own
// "no cross-episode leakage" requirement, here for live inference
// rather than rollout collection).
func TestRecurrentActorResetClearsCarriedSubPolicyState(t *testing.T) {
	actorA := newTestRecurrentActor(t, 9)
	actorB := newTestRecurrentActor(t, 9)
	obs := rl.Observation{Values: make([]float32, testActorObsSize)}

	// Drive actorA through several steps so its sub-policies accumulate
	// nonzero carried state, then Reset it; actorB never acts at all, so
	// its sub-policies' state starts and stays at zero. If Reset
	// correctly clears carried state, both actors must now produce the
	// exact same decision sequence from an identical rng draw, since
	// there is nothing left to distinguish them.
	for step := range testActorSubgoalInterval * 2 {
		_, err := actorA.ActWithInfo(obs, nil, rand.New(rand.NewPCG(uint64(step), uint64(step+1))))
		require.NoError(t, err)
	}
	actorA.Reset()

	for step := range testActorSubgoalInterval * 2 {
		rng := rand.New(rand.NewPCG(uint64(100+step), uint64(100+step+1)))
		decisionA, err := actorA.ActWithInfo(obs, nil, rng)
		require.NoError(t, err)

		rng2 := rand.New(rand.NewPCG(uint64(100+step), uint64(100+step+1)))
		decisionB, err := actorB.ActWithInfo(obs, nil, rng2)
		require.NoError(t, err)

		assert.Equal(t, decisionB.ActiveSubgoal, decisionA.ActiveSubgoal, "step %d", step)
		assert.Equal(t, decisionB.SubDecision.Action, decisionA.SubDecision.Action, "step %d", step)
	}
}
