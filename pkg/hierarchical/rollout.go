package hierarchical

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/mat"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
)

// logProbEpsilon mirrors pkg/ppo's identically-named constant.
const logProbEpsilon float32 = 1e-8

// notifyActiveSubgoal calls env's rl.SubgoalAware hook (if implemented)
// with the newly selected subgoal, and returns the observation the
// sub-policy should act on next: env's rl.SubgoalActivationObserver
// observation if it reports one for this activation, otherwise current
// unchanged. A no-op returning current for any environment that doesn't
// implement rl.SubgoalAware - see that interface's own doc comment.
func notifyActiveSubgoal(env rl.Environment, subgoal Subgoal, current rl.Observation) (rl.Observation, error) {
	aware, ok := env.(rl.SubgoalAware)
	if !ok {
		return current, nil
	}
	if err := aware.SetActiveSubgoal(int(subgoal)); err != nil {
		return rl.Observation{}, fmt.Errorf("hierarchical: notifying environment of active subgoal %d: %w", subgoal, err)
	}
	if observer, ok := env.(rl.SubgoalActivationObserver); ok {
		if fresh, ok := observer.SubgoalActivationObservation(); ok {
			return fresh, nil
		}
	}
	return current, nil
}

// subgoalTerminated reports whether env implements rl.SubgoalTerminator
// and reports that the active subgoal terminated on the most recent Step.
func subgoalTerminated(env rl.Environment) bool {
	terminator, ok := env.(rl.SubgoalTerminator)
	return ok && terminator.SubgoalTermination() != ""
}

// HierarchicalRollout is one episode's worth of collected experience,
// split into the meta-controller's stream (one transition per
// subgoal-decision interval) and, per subgoal, one *ppo.Rollout per
// contiguous interval that subgoal was active.
//
// Sub-policy activity within a single episode is not always
// contiguous: the meta-controller can reactivate the same subgoal
// again later, with a different subgoal active in between. Each
// activation interval is kept as its own *ppo.Rollout — rather than one
// concatenated Rollout per subgoal — specifically so ppo.ComputeGAE
// bootstraps correctly at the end of each interval, instead of treating
// two chronologically-disjoint intervals as one continuous trajectory
// (which would bootstrap an interval's last step from an unrelated
// interval's first value estimate).
type HierarchicalRollout struct {
	MetaRollout *ppo.Rollout
	SubRollouts map[Subgoal][]*ppo.Rollout
	// MetaProbabilities is the meta-controller's full, length-NumSubgoals
	// probability distribution at each meta-decision, index-aligned with
	// MetaRollout.Episode.Transitions/LogProbs/Values (i.e.
	// MetaProbabilities[i] is the distribution
	// MetaRollout.Episode.Transitions[i].Action was sampled from). Kept
	// here rather than on *ppo.Rollout itself since that type is shared
	// with flat, non-hierarchical PPO, which has no equivalent use for
	// it. See docs/plans/17-meta-decision-distribution-recording.md.
	MetaProbabilities [][]float32
}

// selectFromNetworks runs one forward pass each over obs through
// policyNet and valueNet — two independent networks since Trainer now
// trains policy and value as fully disjoint actorcritic.Params (see
// ppo.TrainingNetwork's own doc comment) — and samples a category from
// the policy head's output. Whether that category represents a Subgoal
// (the meta-controller) or a primitive rl.Action (a sub-policy) is
// entirely up to the caller, since both are scored identically. mask,
// when non-nil, excludes disallowed actions the same way
// pkg/ppo/rollout.go's collectTrajectoryFromEnv does — the meta-
// controller has no "illegal subgoal" concept, so callers choosing a
// Subgoal (selectSubgoal) always pass nil here; only a sub-policy's
// primitive-action choice is ever masked (see
// collectHierarchicalTrajectoryFromEnv). Returns the sampled index, its
// log-probability (from the same, possibly-renormalized distribution
// actually sampled from — see maskedActionLogProb), the value head's
// estimate at obs, and the full *unmasked* distribution it was sampled
// from (an independent copy, safe to keep past the next Graph.Forward()
// call on either network).
func selectFromNetworks(policyNet, valueNet *actorcritic.InferenceNetwork, obs rl.Observation, mask []bool, rng *rand.Rand) (index int, logProb, value float32, probabilities []float32, err error) {
	copy(policyNet.Input.Val.Data, obs.Values)
	copy(valueNet.Input.Val.Data, obs.Values)
	policyNet.Graph.Forward()
	valueNet.Graph.Forward()

	action, probabilities, _, err := reinforce.SampleMaskedActionWithProbabilities(policyNet.PolicyOutput.Val, mask, rng)
	if err != nil {
		return 0, 0, 0, nil, err
	}
	return int(action), maskedActionLogProb(policyNet.PolicyOutput.Val, mask, action), valueNet.ValueOutput.Val.Data[0], probabilities, nil
}

// actionLogProb mirrors pkg/ppo's identically-named, unexported
// function (duplicated here for the same reason pkg/actorcritic's
// chain type is duplicated from pkg/policy's: no dependency on another
// package's unexported internals).
func actionLogProb(probs *mat.Matrix, action rl.Action) float32 {
	probability := probs.Data[action]
	if probability < logProbEpsilon {
		probability = logProbEpsilon
	}
	return float32(math.Log(float64(probability)))
}

// maskedActionLogProb mirrors pkg/ppo/rollout.go's identically-named,
// unexported function exactly (duplicated here for the same reason
// actionLogProb above is): the log-probability from the same
// distribution SampleMaskedAction/SampleMaskedActionWithProbabilities
// samples from — illegal actions removed, legal probabilities
// renormalized. Recording the unnormalized network output here would
// make every masked replay ratio systematically wrong once trainOnMinibatch
// recomputes it during a PPO update.
func maskedActionLogProb(probs *mat.Matrix, mask []bool, action rl.Action) float32 {
	if len(mask) == 0 {
		return actionLogProb(probs, action)
	}
	if int(action) < 0 || int(action) >= len(probs.Data) || int(action) >= len(mask) || !mask[action] {
		return actionLogProb(probs, action)
	}

	var allowedSum float32
	allowedCount := 0
	allAllowed := true
	for i, allowed := range mask {
		if allowed {
			if i < len(probs.Data) {
				allowedSum += probs.Data[i]
			}
			allowedCount++
		} else {
			allAllowed = false
		}
	}
	if allAllowed || allowedCount == 0 || allowedSum <= 0 {
		return actionLogProb(probs, action)
	}

	probability := probs.Data[action] / allowedSum
	if probability < logProbEpsilon {
		probability = logProbEpsilon
	}
	return float32(math.Log(float64(probability)))
}

// selectSubgoal runs one forward pass over obs through the
// meta-controller's policy and value networks and samples a Subgoal,
// additionally returning the full subgoal-probability distribution it
// was sampled from (see HierarchicalRollout.MetaProbabilities). Never
// masked — see selectFromNetworks' own doc comment.
func selectSubgoal(policyNet, valueNet *actorcritic.InferenceNetwork, obs rl.Observation, rng *rand.Rand) (subgoal Subgoal, logProb, value float32, probabilities []float32, err error) {
	index, logProb, value, probabilities, err := selectFromNetworks(policyNet, valueNet, obs, nil, rng)
	if err != nil {
		return 0, 0, 0, nil, fmt.Errorf("hierarchical: selecting subgoal: %w", err)
	}
	return Subgoal(index), logProb, value, probabilities, nil
}

// collectHierarchicalTrajectory runs one episode (up to episodeLen
// steps, ending early if the environment reports Done) against an
// environment built by envFactory, interleaving meta-controller
// decisions (every cfg.SubgoalInterval steps, or at episode start) with
// the currently-active sub-policy's primitive-action decisions. rng
// drives envFactory and every sampling decision.
func collectHierarchicalTrajectory(
	ctx context.Context,
	metaParams *ppo.ActorCriticParams,
	subParams map[Subgoal]*ppo.ActorCriticParams,
	cfg Config,
	envFactory reinforce.EnvFactory,
	episodeLen int,
	rng *rand.Rand,
) (*HierarchicalRollout, error) {
	env, err := envFactory(rng)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: creating environment: %w", err)
	}
	return collectHierarchicalTrajectoryFromEnv(ctx, metaParams, subParams, cfg, env, episodeLen, rng)
}

// collectHierarchicalTrajectoryFromEnv is collectHierarchicalTrajectory's
// shared core: it runs one episode against an already-constructed env
// (only calling env.Reset to start it, never constructing a new one),
// mirroring pkg/ppo/rollout.go's collectTrajectory/collectTrajectoryFromEnv
// split, so it can back both collectHierarchicalTrajectory (builds env
// fresh via an EnvFactory) and Trainer.collectRolloutsSequential/Pool (a
// long-lived, reinforce.PersistentEnvFactory-built env or pool).
func collectHierarchicalTrajectoryFromEnv(
	ctx context.Context,
	metaParams *ppo.ActorCriticParams,
	subParams map[Subgoal]*ppo.ActorCriticParams,
	cfg Config,
	env rl.Environment,
	episodeLen int,
	rng *rand.Rand,
) (*HierarchicalRollout, error) {
	metaPolicyNet, err := actorcritic.NewInferenceNetwork(metaParams.Policy)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: building meta-controller policy inference network: %w", err)
	}
	metaValueNet, err := actorcritic.NewInferenceNetwork(metaParams.Value)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: building meta-controller value inference network: %w", err)
	}

	subPolicyNets := make(map[Subgoal]*actorcritic.InferenceNetwork, cfg.NumSubgoals)
	subValueNets := make(map[Subgoal]*actorcritic.InferenceNetwork, cfg.NumSubgoals)
	for i := range cfg.NumSubgoals {
		subgoal := Subgoal(i)
		policyNet, err := actorcritic.NewInferenceNetwork(subParams[subgoal].Policy)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: building sub-policy policy inference network for subgoal %d: %w", subgoal, err)
		}
		valueNet, err := actorcritic.NewInferenceNetwork(subParams[subgoal].Value)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: building sub-policy value inference network for subgoal %d: %w", subgoal, err)
		}
		subPolicyNets[subgoal] = policyNet
		subValueNets[subgoal] = valueNet
	}

	observation, err := env.Reset(ctx)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: resetting environment: %w", err)
	}

	metaEpisode := &rl.Episode{}
	var metaLogProbs, metaValues []float32
	var metaProbabilities [][]float32
	subRollouts := make(map[Subgoal][]*ppo.Rollout, cfg.NumSubgoals)

	// Interval state: which subgoal is active, the meta-decision that
	// activated it (needed to record the meta-transition once this
	// interval closes), and the sub-level transitions collected during
	// it (needed to record its own *ppo.Rollout segment once it
	// closes). These are function-level variables, reassigned (never
	// redeclared) as each interval closes and the next one begins, so
	// closeInterval's closure always sees the latest state.
	activeSubgoal, metaLogProb, metaValue, metaProbability, err := selectSubgoal(metaPolicyNet, metaValueNet, observation, rng)
	if err != nil {
		return nil, err
	}
	intervalObservation := observation
	if observation, err = notifyActiveSubgoal(env, activeSubgoal, observation); err != nil {
		return nil, err
	}
	segmentEpisode := &rl.Episode{}
	var segmentLogProbs, segmentValues []float32
	var intervalReward float32
	stepsSinceDecision := 0

	closeInterval := func(done bool) {
		metaEpisode.Transitions = append(metaEpisode.Transitions, rl.Transition{
			Observation: intervalObservation,
			Action:      rl.Action(activeSubgoal),
			Reward:      intervalReward,
			Done:        done,
		})
		metaLogProbs = append(metaLogProbs, metaLogProb)
		metaValues = append(metaValues, metaValue)
		metaProbabilities = append(metaProbabilities, metaProbability)

		subRollouts[activeSubgoal] = append(subRollouts[activeSubgoal], &ppo.Rollout{
			Episode:  segmentEpisode,
			LogProbs: segmentLogProbs,
			Values:   segmentValues,
		})
	}

	for range episodeLen {
		augmented := augmentObservation(observation, activeSubgoal, cfg.NumSubgoals)

		var mask []bool
		if masker, ok := env.(rl.ActionMasker); ok {
			mask = masker.ActionMask()
		}

		actionIndex, subLogProb, subValue, _, err := selectFromNetworks(subPolicyNets[activeSubgoal], subValueNets[activeSubgoal], augmented, mask, rng)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: selecting action: %w", err)
		}
		action := rl.Action(actionIndex)

		result, err := env.Step(ctx, action)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: stepping environment: %w", err)
		}

		segmentEpisode.Transitions = append(segmentEpisode.Transitions, rl.Transition{
			Observation: augmented,
			Action:      action,
			Reward:      result.Reward,
			Done:        result.Done,
			Mask:        mask,
		})
		segmentLogProbs = append(segmentLogProbs, subLogProb)
		segmentValues = append(segmentValues, subValue)

		// The meta-controller is trained on the episode task's share of
		// the reward (rl.TaskRewarder); the sub-policy above keeps the full
		// step reward.
		intervalReward += rl.TaskRewardOf(env, result)
		stepsSinceDecision++
		observation = result.Observation

		if result.Done {
			closeInterval(true)
			stepsSinceDecision = 0
			break
		}

		// Re-decide when the active subgoal terminated on its own this
		// step (rl.SubgoalTerminator), or when SubgoalInterval steps
		// have passed since the last decision - a fixed interval for an
		// environment that never reports termination, a safety-valve
		// cap for one that does.
		if subgoalTerminated(env) || stepsSinceDecision >= cfg.SubgoalInterval {
			closeInterval(false)

			intervalObservation = observation
			activeSubgoal, metaLogProb, metaValue, metaProbability, err = selectSubgoal(metaPolicyNet, metaValueNet, intervalObservation, rng)
			if err != nil {
				return nil, err
			}
			if observation, err = notifyActiveSubgoal(env, activeSubgoal, observation); err != nil {
				return nil, err
			}
			segmentEpisode = &rl.Episode{}
			segmentLogProbs = nil
			segmentValues = nil
			intervalReward = 0
			stepsSinceDecision = 0
		}
	}

	// The loop above only closes an interval when the environment
	// reports Done or a full SubgoalInterval elapses; if episodeLen is
	// exhausted first, one more still-open, non-terminal interval needs
	// closing so its steps aren't silently dropped.
	if stepsSinceDecision > 0 {
		closeInterval(false)
	}

	return &HierarchicalRollout{
		MetaRollout:       &ppo.Rollout{Episode: metaEpisode, LogProbs: metaLogProbs, Values: metaValues},
		SubRollouts:       subRollouts,
		MetaProbabilities: metaProbabilities,
	}, nil
}
