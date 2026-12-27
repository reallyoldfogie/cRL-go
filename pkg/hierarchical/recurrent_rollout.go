package hierarchical

import (
	"context"
	"fmt"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
)

// HierarchicalRecurrentRollout is HierarchicalRollout's recurrent
// counterpart (see docs/plans/21-hierarchical-recurrence-and-configurable-depth.md,
// Part B): MetaRollout and every entry of SubRollouts carry the LSTM
// hidden/cell state fed into each of their steps (ppo.RecurrentRollout's
// own HPrevs/CPrevs — see its doc comment), rather than being plain
// ppo.Rollouts.
//
// A sub-policy's *ppo.RecurrentRollout here is still one segment per
// contiguous activation interval — same reasoning as HierarchicalRollout
// (GAE must never bootstrap across a gap where a different subgoal was
// active) — but unlike the non-recurrent case, the underlying LSTM state
// a segment's HPrevs[0]/CPrevs[0] records is *not* reset to zero at that
// segment's start: collectHierarchicalRecurrentTrajectory builds one
// actorcritic.RecurrentInferenceNetwork per Subgoal, persisted across the
// whole trajectory and never explicitly reset between reactivations, so
// a later segment's starting state is simply whatever that subgoal's
// network last left it at the end of its own previous activation
// (persist/resume — see this document's own Status/open-design-question
// note). The meta-controller has no reactivation concept (it's always
// active, just at a coarser cadence), so its own single
// *ppo.RecurrentRollout's state threads continuously across every
// decision in the episode.
type HierarchicalRecurrentRollout struct {
	MetaRollout *ppo.RecurrentRollout
	SubRollouts map[Subgoal][]*ppo.RecurrentRollout
	// MetaProbabilities mirrors HierarchicalRollout.MetaProbabilities;
	// see its own doc comment.
	MetaProbabilities [][]float32
}

// selectFromRecurrentNetwork runs one forward pass over obs through net,
// using whatever (h, c) net currently carries as input, samples a
// category from its policy head, and threads the step's HOut/COut (and
// ValueHOut/ValueCOut) into net's own HPrevIn/CPrevIn (ValueHPrevIn/
// ValueCPrevIn) for the next call — exactly like
// actorcritic.RecurrentActor.Act, but also returning the *incoming*
// state (the snapshot taken before Forward, i.e. what net.HPrevIn/
// CPrevIn/ValueHPrevIn/ValueCPrevIn held when this call started) for the
// caller to record onto a ppo.RecurrentRollout, mirroring
// ppo.collectRecurrentTrajectoryFromEnv's own per-step recording. mask
// behaves exactly as it does for selectFromNetworks (rollout.go) — nil
// for the meta-controller (selectSubgoalRecurrent), the environment's
// real action mask for a sub-policy's primitive-action choice (see
// collectHierarchicalRecurrentTrajectoryFromEnv).
func selectFromRecurrentNetwork(net *actorcritic.RecurrentInferenceNetwork, obs rl.Observation, mask []bool, rng *rand.Rand) (index int, logProb, value float32, probabilities []float32, hPrev, cPrev, valueHPrev, valueCPrev []float32, err error) {
	hPrev = append([]float32(nil), net.HPrevIn.Val.Data...)
	cPrev = append([]float32(nil), net.CPrevIn.Val.Data...)
	valueHPrev = append([]float32(nil), net.ValueHPrevIn.Val.Data...)
	valueCPrev = append([]float32(nil), net.ValueCPrevIn.Val.Data...)

	copy(net.Input.Val.Data, obs.Values)
	net.Graph.Forward()

	action, probabilities, _, err := reinforce.SampleMaskedActionWithProbabilities(net.PolicyOutput.Val, mask, rng)
	if err != nil {
		return 0, 0, 0, nil, nil, nil, nil, nil, err
	}

	logProb = maskedActionLogProb(net.PolicyOutput.Val, mask, action)
	value = net.ValueOutput.Val.Data[0]

	copy(net.HPrevIn.Val.Data, net.HOut.Val.Data)
	copy(net.CPrevIn.Val.Data, net.COut.Val.Data)
	copy(net.ValueHPrevIn.Val.Data, net.ValueHOut.Val.Data)
	copy(net.ValueCPrevIn.Val.Data, net.ValueCOut.Val.Data)

	return int(action), logProb, value, probabilities, hPrev, cPrev, valueHPrev, valueCPrev, nil
}

// selectSubgoalRecurrent is selectFromRecurrentNetwork for the
// meta-controller, mirroring selectSubgoal's own relationship to
// selectFromNetwork. Never masked — see selectFromRecurrentNetwork's own
// doc comment.
func selectSubgoalRecurrent(net *actorcritic.RecurrentInferenceNetwork, obs rl.Observation, rng *rand.Rand) (subgoal Subgoal, logProb, value float32, probabilities, hPrev, cPrev, valueHPrev, valueCPrev []float32, err error) {
	index, logProb, value, probabilities, hPrev, cPrev, valueHPrev, valueCPrev, err := selectFromRecurrentNetwork(net, obs, nil, rng)
	if err != nil {
		return 0, 0, 0, nil, nil, nil, nil, nil, fmt.Errorf("hierarchical: selecting subgoal: %w", err)
	}
	return Subgoal(index), logProb, value, probabilities, hPrev, cPrev, valueHPrev, valueCPrev, nil
}

// collectHierarchicalRecurrentTrajectory is collectHierarchicalTrajectory's
// recurrent counterpart: identical decision structure (meta-controller
// decides every cfg.SubgoalInterval steps, or at episode start; the
// active subgoal's sub-policy acts every step), but driving
// actorcritic.RecurrentInferenceNetworks instead of InferenceNetworks and
// recording each step's incoming (h, c) onto the result — see
// HierarchicalRecurrentRollout's own doc comment for why persistence
// across reactivations falls out of this almost for free: subNets is
// built once per Subgoal, before the loop, and nothing below ever
// resets a subgoal's network state when it's deactivated and later
// reactivated.
//
// Builds env via envFactory then delegates to
// collectHierarchicalRecurrentTrajectoryFromEnv — see that function's own
// doc comment for the already-built-env case this split exists for
// (persistent-env rollout collection), mirroring
// collectHierarchicalTrajectory/collectHierarchicalTrajectoryFromEnv's
// own split in rollout.go.
func collectHierarchicalRecurrentTrajectory(
	ctx context.Context,
	metaParams *actorcritic.RecurrentParams,
	subParams map[Subgoal]*actorcritic.RecurrentParams,
	cfg Config,
	envFactory reinforce.EnvFactory,
	episodeLen int,
	rng *rand.Rand,
) (*HierarchicalRecurrentRollout, error) {
	env, err := envFactory(rng)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: creating environment: %w", err)
	}

	return collectHierarchicalRecurrentTrajectoryFromEnv(ctx, metaParams, subParams, cfg, env, episodeLen, rng)
}

// collectHierarchicalRecurrentTrajectoryFromEnv is
// collectHierarchicalRecurrentTrajectory's shared core, run against an
// already-constructed env instead of building one via an EnvFactory —
// mirroring collectHierarchicalTrajectoryFromEnv's own relationship to
// collectHierarchicalTrajectory, so persistent-env rollout collection
// (RecurrentTrainer.collectHierarchicalRecurrentRolloutsSequential/Pool)
// can reuse this without rebuilding env every episode.
func collectHierarchicalRecurrentTrajectoryFromEnv(
	ctx context.Context,
	metaParams *actorcritic.RecurrentParams,
	subParams map[Subgoal]*actorcritic.RecurrentParams,
	cfg Config,
	env rl.Environment,
	episodeLen int,
	rng *rand.Rand,
) (*HierarchicalRecurrentRollout, error) {
	metaNet, err := actorcritic.NewRecurrentInferenceNetwork(metaParams)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: building meta-controller recurrent inference network: %w", err)
	}

	subNets := make(map[Subgoal]*actorcritic.RecurrentInferenceNetwork, cfg.NumSubgoals)
	for i := range cfg.NumSubgoals {
		subgoal := Subgoal(i)
		net, err := actorcritic.NewRecurrentInferenceNetwork(subParams[subgoal])
		if err != nil {
			return nil, fmt.Errorf("hierarchical: building sub-policy recurrent inference network for subgoal %d: %w", subgoal, err)
		}
		subNets[subgoal] = net
	}

	observation, err := env.Reset(ctx)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: resetting environment: %w", err)
	}

	metaEpisode := &rl.Episode{}
	var metaLogProbs, metaValues []float32
	var metaProbabilities [][]float32
	var metaHPrevs, metaCPrevs, metaValueHPrevs, metaValueCPrevs [][]float32
	subRollouts := make(map[Subgoal][]*ppo.RecurrentRollout, cfg.NumSubgoals)

	// Interval state, mirroring collectHierarchicalTrajectory's own
	// function-level variables exactly (see its doc comment), extended
	// with the meta-decision's and the current segment's recorded
	// incoming states.
	activeSubgoal, metaLogProb, metaValue, metaProbability, metaHPrev, metaCPrev, metaValueHPrev, metaValueCPrev, err := selectSubgoalRecurrent(metaNet, observation, rng)
	if err != nil {
		return nil, err
	}
	intervalObservation := observation
	if observation, err = notifyActiveSubgoal(env, activeSubgoal, observation); err != nil {
		return nil, err
	}
	segmentEpisode := &rl.Episode{}
	var segmentLogProbs, segmentValues []float32
	var segmentHPrevs, segmentCPrevs, segmentValueHPrevs, segmentValueCPrevs [][]float32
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
		metaHPrevs = append(metaHPrevs, metaHPrev)
		metaCPrevs = append(metaCPrevs, metaCPrev)
		metaValueHPrevs = append(metaValueHPrevs, metaValueHPrev)
		metaValueCPrevs = append(metaValueCPrevs, metaValueCPrev)

		subRollouts[activeSubgoal] = append(subRollouts[activeSubgoal], &ppo.RecurrentRollout{
			Rollout:     &ppo.Rollout{Episode: segmentEpisode, LogProbs: segmentLogProbs, Values: segmentValues},
			HPrevs:      segmentHPrevs,
			CPrevs:      segmentCPrevs,
			ValueHPrevs: segmentValueHPrevs,
			ValueCPrevs: segmentValueCPrevs,
		})
	}

	for range episodeLen {
		augmented := augmentObservation(observation, activeSubgoal, cfg.NumSubgoals)

		var mask []bool
		if masker, ok := env.(rl.ActionMasker); ok {
			mask = masker.ActionMask()
		}

		actionIndex, subLogProb, subValue, _, subHPrev, subCPrev, subValueHPrev, subValueCPrev, err := selectFromRecurrentNetwork(subNets[activeSubgoal], augmented, mask, rng)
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
		segmentHPrevs = append(segmentHPrevs, subHPrev)
		segmentCPrevs = append(segmentCPrevs, subCPrev)
		segmentValueHPrevs = append(segmentValueHPrevs, subValueHPrev)
		segmentValueCPrevs = append(segmentValueCPrevs, subValueCPrev)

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
			activeSubgoal, metaLogProb, metaValue, metaProbability, metaHPrev, metaCPrev, metaValueHPrev, metaValueCPrev, err = selectSubgoalRecurrent(metaNet, intervalObservation, rng)
			if err != nil {
				return nil, err
			}
			if observation, err = notifyActiveSubgoal(env, activeSubgoal, observation); err != nil {
				return nil, err
			}
			segmentEpisode = &rl.Episode{}
			segmentLogProbs, segmentValues = nil, nil
			segmentHPrevs, segmentCPrevs, segmentValueHPrevs, segmentValueCPrevs = nil, nil, nil, nil
			intervalReward = 0
			stepsSinceDecision = 0
		}
	}

	if stepsSinceDecision > 0 {
		closeInterval(false)
	}

	return &HierarchicalRecurrentRollout{
		MetaRollout: &ppo.RecurrentRollout{
			Rollout:     &ppo.Rollout{Episode: metaEpisode, LogProbs: metaLogProbs, Values: metaValues},
			HPrevs:      metaHPrevs,
			CPrevs:      metaCPrevs,
			ValueHPrevs: metaValueHPrevs,
			ValueCPrevs: metaValueCPrevs,
		},
		SubRollouts:       subRollouts,
		MetaProbabilities: metaProbabilities,
	}, nil
}
