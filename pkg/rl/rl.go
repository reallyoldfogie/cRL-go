// Package rl defines the environment-agnostic types (Observation, Action,
// StepResult, Environment) and experience representation (Transition,
// Episode) shared by every RL training algorithm in this module,
// decoupling pkg/reinforce and pkg/policy from any specific environment
// implementation (e.g. pkg/snakeenv, pkg/gridworldenv).
package rl

import "context"

// Observation is the fixed-length numeric feature vector a policy
// network consumes at each step. Every Environment implementation must
// produce Observations of the same length (see Environment.ObservationSize).
type Observation struct {
	Values []float32
}

// Action is an opaque index into an environment's action space. What
// index N actually means (a grid move, a high-level game command, ...)
// is defined entirely by the Environment implementation, and, in turn,
// by whatever consumes an Environment's chosen Action outside of it.
type Action int

// StepResult is what an Environment reports after applying an Action:
// the resulting Observation, the reward earned, and whether the episode
// has ended.
type StepResult struct {
	Observation Observation
	Reward      float32
	Done        bool
}

// Environment is the minimal surface pkg/reinforce needs to collect
// rollouts and train a policy: reset to a fresh episode, and advance one
// step at a time. Implementations are free to be cheap and stateless
// (e.g. pkg/snakeenv, safe to construct per rollout goroutine) or slow
// and stateful (e.g. a live game-session adapter); Environment itself
// makes no promises about construction cost or concurrency safety across
// instances, so callers should not assume every implementation can be
// built and run in parallel the way pkg/snakeenv can. See
// pkg/reinforce.EnvFactory (construct a fresh Environment per episode)
// and pkg/reinforce.PersistentEnvFactory (construct one Environment
// once and Reset it between episodes) for the two ways a caller can
// drive one.
//
// Reset and Step take a context.Context so a caller can cancel or time
// out a call against an Environment that can block (e.g. a live game
// session waiting on a network round-trip) — none of this module's own
// toy environments need this, but a real environment adapter built on
// this interface may.
type Environment interface {
	// Reset starts a new episode and returns the initial Observation.
	Reset(ctx context.Context) (Observation, error)
	// Step applies action and returns the resulting StepResult.
	Step(ctx context.Context, action Action) (StepResult, error)
	// ObservationSize is the fixed length of every Observation this
	// Environment produces.
	ObservationSize() int
	// ActionSpace is the number of distinct actions this Environment
	// accepts, i.e. valid Actions are in [0, ActionSpace()).
	ActionSpace() int
}

// Transition records one (observation, action, reward) step of
// experience, plus whether it ended the episode.
type Transition struct {
	Observation Observation
	Action      Action
	Reward      float32
	Done        bool
	// Mask is the ActionMasker legality mask (if any) that was in effect
	// when Action was sampled for this step — nil if the environment
	// doesn't implement ActionMasker, or reported every action legal.
	// Recorded here (rather than recomputed later) because it reflects
	// environment state at the time of the step, which a later replay
	// pass (see pkg/reinforce.Trainer.trainOnRollouts,
	// pkg/ppo.Trainer.trainOnMinibatch) has no other way to reconstruct.
	Mask []bool
}

// ActionMasker is optionally implemented by an Environment that can
// report which of its actions are currently legal, letting a trainer
// exclude structurally-invalid actions from sampling instead of wasting
// probability mass on ones that can never produce useful reward (e.g. a
// Craft action when no craft target is configured). Most environments
// (snakeenv, gridworldenv) have no such distinction and don't need to
// implement this.
//
// See docs/plans/19-training-time-action-masking.md for the failure
// mode this exists to prevent and how a mask flows from here through
// both rollout collection and gradient computation.
type ActionMasker interface {
	// ActionMask returns a []bool of length ActionSpace(), true for each
	// currently-legal action, reflecting state as of the most recent
	// Reset/Step call. A nil return (or all-true) means no masking is
	// currently needed.
	ActionMask() []bool
}

// SubgoalAware is optionally implemented by an Environment that wants to
// know which coarse subgoal a pkg/hierarchical meta-controller currently
// has active, so it can translate that index into whatever its own,
// caller-supplied meaning is (see pkg/hierarchical.Subgoal's own doc
// comment: that package never assigns subgoal indices any meaning
// itself - only the environment-specific caller does). Most
// environments (snakeenv, gridworldenv, and every non-hierarchical
// training path) have no such distinction and don't need to implement
// this.
//
// Called by pkg/hierarchical's own rollout collection
// (collectHierarchicalTrajectoryFromEnv/...RecurrentTrajectoryFromEnv)
// immediately after each subgoal selection - both the first one at
// episode start and every later one made when a Config.SubgoalInterval
// boundary is reached - never once per primitive step, unlike
// ActionMasker's own re-query-every-step contract, since a subgoal only
// actually changes at those decision points.
//
// Deliberately NOT called by Actor/RecurrentActor's own live-inference
// ActWithInfo: those are decoupled from any specific Environment by
// design (ActWithInfo takes only an Observation, never an Environment),
// so they have nothing to call this on. A caller driving live inference
// against a real Environment (e.g. mc-rsi-trainer's own leapfrog
// evaluation loop) can read the returned Decision's own ActiveSubgoal
// field and call this interface itself instead - see Decision's doc
// comment.
type SubgoalAware interface {
	// SetActiveSubgoal tells the environment which subgoal index is now
	// active. May return an error if subgoal doesn't resolve to anything
	// the environment knows how to act on (e.g. an index outside
	// whatever subgoal-to-task mapping the caller configured) - such an
	// error aborts rollout collection, the same way any other Step/Reset
	// error already does.
	SetActiveSubgoal(subgoal int) error
}

// SubgoalActivationObserver is optionally implemented by a SubgoalAware
// Environment whose observation depends on which subgoal is active (e.g.
// the subgoal changes the target the observation measures distance to).
// Without it, the first primitive action of a newly activated subgoal is
// chosen from the observation the preceding Step (or Reset) returned,
// which was built for the previous subgoal.
//
// pkg/hierarchical's rollouts query it immediately after each
// SetActiveSubgoal call and, when ok is true, use the returned
// observation in place of the one they held for the sub-policy's next
// action. The meta-controller's own decision (and its recorded
// transition) still uses the pre-switch observation: the decision was
// made on the world as it was.
type SubgoalActivationObserver interface {
	// SubgoalActivationObservation returns the observation built by the
	// most recent SetActiveSubgoal call, with ok true, if that call
	// started a new activation that changed what the environment
	// observes. ok is false if it didn't (e.g. a continuation of the
	// same subgoal), in which case the caller keeps the observation it
	// already holds.
	SubgoalActivationObservation() (obs Observation, ok bool)
}

// SubgoalTerminator is optionally implemented by an Environment that can
// report when the currently-active subgoal (see SubgoalAware) has
// terminated on its own, without ending the outer episode - e.g. the
// task a subgoal stands for just succeeded. This is the options
// framework's termination condition β(s): a pkg/hierarchical
// meta-controller can use it to re-decide as soon as an activation is
// actually finished, instead of only at fixed Config.SubgoalInterval
// boundaries.
//
// It is a side channel because StepResult deliberately carries no Info
// map. Like ActionMasker it reflects state as of the most recent Step
// call, and is re-queried after every Step.
type SubgoalTerminator interface {
	// SubgoalTermination returns a non-empty reason (e.g. "goto",
	// "mine", "chain") if the active subgoal terminated on the most
	// recent Step, or "" otherwise. It must return "" on any step whose
	// StepResult.Done is true - the episode boundary already ends the
	// activation - and "" after Reset until a later Step terminates one.
	SubgoalTermination() string
}

// TaskRewarder is optionally implemented by an Environment whose step
// reward mixes the episode's own task with rewards for whatever subgoal
// is active (see SubgoalAware). TaskReward is the part of the most
// recent Step's reward that counts toward the episode's task: a
// pkg/hierarchical meta-controller is trained on it instead of
// StepResult.Reward, while the sub-policies keep StepResult.Reward.
//
// Without it, a meta-controller paid the full step reward learns to
// pick whichever subgoal pays fastest, whether or not it serves the
// episode (found live 2026-12-27: a 1-3 step goto subgoal, re-picked
// about 44 times an episode, was most of the return).
//
// Like SubgoalTerminator it is a side channel reflecting the most recent
// Step. An environment with no subgoal in control must return exactly
// StepResult.Reward, so callers can use it unconditionally.
type TaskRewarder interface {
	TaskReward() float32
}

// TaskRewardOf returns env's TaskReward for the step that produced
// result, or result.Reward if env doesn't implement TaskRewarder.
func TaskRewardOf(env Environment, result StepResult) float32 {
	if rewarder, ok := env.(TaskRewarder); ok {
		return rewarder.TaskReward()
	}
	return result.Reward
}

// Episode is one full trajectory: the ordered sequence of Transitions
// collected between a Reset and the episode ending (Done, or the
// collector's step limit), regardless of whether that's 80 grid moves in
// Snake or a dozen high-level decisions in a very different environment.
type Episode struct {
	Transitions []Transition
}

// Decision is the result of a policy's action-selection process,
// exposing the full distribution that produced the sampled Action
// instead of only the outcome, so a caller can audit why a decision
// was made rather than only observe what it was. See
// pkg/policy.Actor.ActWithInfo and pkg/actorcritic.Actor.ActWithInfo,
// and docs/plans/16-decision-auditing-and-explainability.md.
type Decision struct {
	Action Action `json:"action"`
	// Probabilities is the final distribution Action was sampled from:
	// the policy's own output, renormalized over whatever action mask
	// (if any) was applied. Its length is always the environment's
	// ActionSpace(); it sums to 1 over legal actions and is 0
	// elsewhere.
	Probabilities []float32 `json:"probabilities"`
	// RawProbabilities is the policy's output distribution before any
	// mask was applied, letting a caller distinguish "confidently chose
	// this among several legal options" from "only one option was
	// legal in the first place." Identical to Probabilities when no
	// mask was given.
	RawProbabilities []float32 `json:"raw_probabilities"`
	// Value is the critic's estimated value of the observation that
	// produced this Decision. HasValue is false for a policy with no
	// critic (e.g. pkg/policy.Actor), distinguishing "no value head"
	// from a genuinely-estimated value of 0.
	Value    float32 `json:"value"`
	HasValue bool    `json:"has_value"`
}
