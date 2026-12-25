package hierarchical

import (
	"fmt"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
)

// RecurrentActor is Actor's recurrent counterpart (see
// docs/plans/21-hierarchical-recurrence-and-configurable-depth.md, Part
// B), driving a meta-controller actorcritic.RecurrentActor and one
// sub-policy actorcritic.RecurrentActor per Subgoal instead of Actor's
// stateless actorcritic.Actors. Each wrapped actorcritic.RecurrentActor
// already carries its own persistent (h, c) across calls (see
// actorcritic.RecurrentActor's own doc comment), so — exactly like
// collectHierarchicalRecurrentTrajectory — a sub-policy's memory persists
// across reactivations within one episode simply because nothing here
// ever resets an individual subActors entry except Reset itself.
//
// Not safe for concurrent use by multiple goroutines evaluating
// different episodes at once, for the same reason
// actorcritic.RecurrentActor isn't — see its own doc comment.
type RecurrentActor struct {
	metaActor *actorcritic.RecurrentActor
	subActors map[Subgoal]*actorcritic.RecurrentActor

	numSubgoals     int
	subgoalInterval int

	activeSubgoal      Subgoal
	stepsSinceDecision int
}

// NewRecurrentActor builds a RecurrentActor from a previously-trained
// meta-controller and every sub-policy's actorcritic.RecurrentParams
// (e.g. from RecurrentTrainer.Params() or RecurrentLoadFile), mirroring
// NewActor's own validation.
func NewRecurrentActor(metaParams *actorcritic.RecurrentParams, subParams map[Subgoal]*actorcritic.RecurrentParams, subgoalInterval int) (*RecurrentActor, error) {
	numSubgoals := len(subParams)
	if numSubgoals <= 0 {
		return nil, fmt.Errorf("hierarchical: num_subgoals must be positive, got %d", numSubgoals)
	}
	if subgoalInterval <= 0 {
		return nil, fmt.Errorf("hierarchical: subgoal_interval must be positive, got %d", subgoalInterval)
	}

	metaActor, err := actorcritic.NewRecurrentActor(metaParams)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: building meta-controller recurrent actor: %w", err)
	}

	subActors := make(map[Subgoal]*actorcritic.RecurrentActor, numSubgoals)
	for i := range numSubgoals {
		subgoal := Subgoal(i)
		params, ok := subParams[subgoal]
		if !ok {
			return nil, fmt.Errorf("hierarchical: missing sub-policy params for subgoal %d", subgoal)
		}
		subActor, err := actorcritic.NewRecurrentActor(params)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: building sub-policy recurrent actor for subgoal %d: %w", subgoal, err)
		}
		subActors[subgoal] = subActor
	}

	return &RecurrentActor{
		metaActor:       metaActor,
		subActors:       subActors,
		numSubgoals:     numSubgoals,
		subgoalInterval: subgoalInterval,
	}, nil
}

// Reset clears RecurrentActor's per-episode state: stepsSinceDecision
// (as Actor.Reset does) plus every wrapped actorcritic.RecurrentActor's
// own carried (h, c) — the meta-controller's and every sub-policy's,
// whichever was active or not at the end of the previous episode — so
// persistence never leaks across episode boundaries (mirroring
// collectHierarchicalRecurrentTrajectory's own "no cross-episode
// leakage" property, achieved there by building fresh
// RecurrentInferenceNetworks per trajectory instead).
func (a *RecurrentActor) Reset() {
	a.stepsSinceDecision = 0
	a.metaActor.Reset()
	for _, sub := range a.subActors {
		sub.Reset()
	}
}

// SubgoalTerminated mirrors Actor.SubgoalTerminated: the next
// Act/ActWithInfo call makes a fresh meta-decision. Every wrapped
// actor's carried (h, c) is kept - termination ends an activation, not
// the episode.
func (a *RecurrentActor) SubgoalTerminated() {
	a.stepsSinceDecision = 0
}

// Act behaves like ActWithInfo, returning only the sampled rl.Action
// that should be applied to the environment, mirroring Actor.Act.
func (a *RecurrentActor) Act(obs rl.Observation, mask []bool, rng *rand.Rand) (rl.Action, error) {
	decision, err := a.ActWithInfo(obs, mask, rng)
	if err != nil {
		return 0, err
	}
	return decision.SubDecision.Action, nil
}

// ActWithInfo mirrors Actor.ActWithInfo's own doc comment exactly — same
// decision process, same Decision shape, same mask treatment (applied
// only to the sub-policy's primitive-action choice, never the
// meta-controller's subgoal choice) — but against each wrapped
// actorcritic.RecurrentActor instead of a stateless actorcritic.Actor.
func (a *RecurrentActor) ActWithInfo(obs rl.Observation, mask []bool, rng *rand.Rand) (Decision, error) {
	return a.ActWithActivation(obs, mask, rng, nil)
}

// ActWithActivation is ActWithInfo with an ActivationFunc hook: when a
// meta-decision is made this call, activate (if non-nil) runs after the
// subgoal is chosen and before the sub-policy acts, and may replace the
// observation and mask the sub-policy acts on. See ActivationFunc.
func (a *RecurrentActor) ActWithActivation(obs rl.Observation, mask []bool, rng *rand.Rand, activate ActivationFunc) (Decision, error) {
	var metaDecision rl.Decision
	metaDecisionMade := false

	if a.stepsSinceDecision == 0 {
		decision, err := a.metaActor.ActWithInfo(obs, nil, rng)
		if err != nil {
			return Decision{}, fmt.Errorf("hierarchical: selecting subgoal: %w", err)
		}
		a.activeSubgoal = Subgoal(decision.Action)
		metaDecision = decision
		metaDecisionMade = true
		if activate != nil {
			freshObs, freshMask, replace, err := activate(a.activeSubgoal)
			if err != nil {
				return Decision{}, err
			}
			if replace {
				obs, mask = freshObs, freshMask
			}
		}
	}

	subActor, ok := a.subActors[a.activeSubgoal]
	if !ok {
		return Decision{}, fmt.Errorf("hierarchical: no sub-policy actor for subgoal %d", a.activeSubgoal)
	}

	subDecision, err := subActor.ActWithInfo(augmentObservation(obs, a.activeSubgoal, a.numSubgoals), mask, rng)
	if err != nil {
		return Decision{}, err
	}

	a.stepsSinceDecision++
	if a.stepsSinceDecision >= a.subgoalInterval {
		a.stepsSinceDecision = 0
	}

	return Decision{
		SubDecision:      subDecision,
		ActiveSubgoal:    a.activeSubgoal,
		MetaDecision:     metaDecision,
		MetaDecisionMade: metaDecisionMade,
	}, nil
}
