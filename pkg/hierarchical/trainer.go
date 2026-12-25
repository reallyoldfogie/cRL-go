package hierarchical

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sync"
	"sync/atomic"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/config"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
)

// EpochStats summarizes one hierarchical training epoch. SubUpdateCounts
// only has an entry for a subgoal that was actually activated somewhere
// in the batch this epoch; a subgoal that was never chosen has no
// entry, rather than a spurious 0, since "never trained this epoch" and
// "trained but happened to need 0 minibatches" are different things
// worth being able to tell apart.
//
// PolicyLoss through ValueGradientNorm mirror ppo.EpochStats' own
// identically-named fields exactly (see its doc comment for their
// per-step/per-update averaging convention), except pooled across every
// stream (the meta-controller's and every active subgoal's minibatches)
// into one running total rather than broken down per stream — a
// deliberate aggregate design, kept flat like ppo.EpochStats' own,
// rather than exploding into a per-stream breakdown on top of the
// MetaUpdateCount/SubUpdateCounts one already here.
type EpochStats struct {
	Epoch           int
	AverageReturn   float32
	SampleCount     int
	MetaUpdateCount int
	SubUpdateCounts map[Subgoal]int

	PolicyLoss          float32
	ValueLoss           float32
	Entropy             float32
	AdvantageMean       float32
	AdvantageStd        float32
	AdvantageMin        float32
	AdvantageMax        float32
	GradientNorm        float32
	AppliedGradientNorm float32
	PolicyGradientNorm  float32
	ValueGradientNorm   float32
}

// Trainer runs the hierarchical PPO training loop described in
// docs/plans/11-hierarchical-meta-controller-and-subpolicies.md: a
// meta-controller and one sub-policy per subgoal, each an independent
// ppo.ActorCriticParams/ppo.TrainingNetwork/actorcritic.Adam triple,
// trained with the exact same GAE-then-PPO-clip recipe pkg/ppo.Trainer
// uses for a single flat policy. See ppo.NewTrainingNetwork and
// ppo.ComputeGAE, both reused directly here rather than reimplemented.
//
// Each stream's Policy and Value branches are two fully independent
// *actorcritic.Params instances (never shared), mirroring
// pkg/ppo.Trainer's own split — see ppo.TrainingNetwork's doc comment
// for why a single shared trunk can't separate its gradient into a
// policy-only/value-only contribution, which this split exists to make
// possible (PolicyGradientNorm/ValueGradientNorm above).
type Trainer struct {
	settings   config.Settings
	cfg        Config
	envFactory reinforce.EnvFactory

	// persistentEnv/persistentEnvs mirror pkg/ppo.Trainer's own fields
	// of the same name exactly (see NewWithPersistentEnv/
	// NewWithPersistentEnvPool's doc comments) — at most one of
	// envFactory/persistentEnv/persistentEnvs is set.
	persistentEnv  rl.Environment
	persistentEnvs []rl.Environment

	metaParams  *ppo.ActorCriticParams
	metaNetwork *ppo.TrainingNetwork
	metaAdam    *actorcritic.Adam

	subParams   map[Subgoal]*ppo.ActorCriticParams
	subNetworks map[Subgoal]*ppo.TrainingNetwork
	subAdams    map[Subgoal]*actorcritic.Adam
}

// initWorkerIndex and metaShuffleWorkerIndex mirror pkg/ppo.Trainer's
// identically-purposed constants: distinct, negative worker indices
// (rollout-collection's own worker indices are always >= 0) used to
// derive one-off deterministic RNG streams via reinforce.WorkerRNG.
const (
	initWorkerIndex        = -1
	metaShuffleWorkerIndex = -2
)

// subShuffleWorkerIndex returns subgoal's own distinct, negative worker
// index for shuffling its minibatch training data, distinct from
// initWorkerIndex, metaShuffleWorkerIndex, and every other subgoal's.
func subShuffleWorkerIndex(subgoal Subgoal) int {
	return -3 - int(subgoal)
}

func lossConfigFrom(settings config.Settings) ppo.LossConfig {
	return ppo.LossConfig{
		ClipEpsilon: settings.ClipEpsilon,
		EntropyCoef: settings.EntropyCoef,
		ValueCoef:   settings.ValueCoef,
	}
}

// InitialParams bundles a previously-trained meta-controller and every
// sub-policy's ppo.ActorCriticParams (independent Policy/Value
// actorcritic.Params branches — see Trainer's own doc comment), for
// resuming a Trainer from a checkpoint (see LoadFile) instead of
// initializing fresh weights via New. Meta must be non-nil and Subs must
// have exactly cfg.NumSubgoals entries (Subgoal(0) through
// Subgoal(cfg.NumSubgoals-1)) for whatever Config is passed to New
// alongside it — New rejects a partially-populated bundle rather than
// silently initializing missing subgoals fresh alongside resumed ones.
// See docs/archive/plans/14-hierarchical-checkpointing.md.
type InitialParams struct {
	Meta *ppo.ActorCriticParams
	Subs map[Subgoal]*ppo.ActorCriticParams
}

// validateInitialParams reports an error if initial is not fully and
// exactly populated for cfg: a non-nil Meta and exactly cfg.NumSubgoals
// entries in Subs with no gaps, so New never silently mixes resumed and
// freshly-initialized networks within one Trainer.
func validateInitialParams(initial *InitialParams, cfg Config) error {
	if initial.Meta == nil {
		return fmt.Errorf("hierarchical: initial params: meta-controller params must not be nil")
	}
	if len(initial.Subs) != cfg.NumSubgoals {
		return fmt.Errorf(
			"hierarchical: initial params: have %d sub-policy params, want %d (Config.NumSubgoals)",
			len(initial.Subs), cfg.NumSubgoals,
		)
	}
	for i := range cfg.NumSubgoals {
		if initial.Subs[Subgoal(i)] == nil {
			return fmt.Errorf("hierarchical: initial params: missing sub-policy params for subgoal %d", i)
		}
	}
	return nil
}

// validateNetworkShape reports an error if params' layer sizes don't
// match expectedInput/expectedHidden/expectedOutput, mirroring
// pkg/ppo.validateParamsShape. name identifies which network (e.g.
// "meta-controller" or "sub-policy 2") a mismatch refers to.
func validateNetworkShape(name string, params *actorcritic.Params, expectedInput, expectedHidden, expectedOutput int) error {
	if params.InputSize() != expectedInput {
		return fmt.Errorf(
			"hierarchical: %s initial params input size %d does not match expected %d",
			name, params.InputSize(), expectedInput,
		)
	}
	if params.HiddenSize() != expectedHidden {
		return fmt.Errorf(
			"hierarchical: %s initial params hidden size %d does not match expected %d",
			name, params.HiddenSize(), expectedHidden,
		)
	}
	if params.OutputSize() != expectedOutput {
		return fmt.Errorf(
			"hierarchical: %s initial params output size %d does not match expected %d",
			name, params.OutputSize(), expectedOutput,
		)
	}
	return nil
}

// validateActorCriticShape validates both of params' Policy and Value
// branches against the same expected sizes, mirroring
// pkg/ppo.newTrainer's validateParamsShape calls on both branches.
func validateActorCriticShape(name string, params *ppo.ActorCriticParams, expectedInput, expectedHidden, expectedOutput int) error {
	if params == nil || params.Policy == nil || params.Value == nil {
		return fmt.Errorf("hierarchical: %s initial params must set both Policy and Value", name)
	}
	if err := validateNetworkShape(name+" policy", params.Policy, expectedInput, expectedHidden, expectedOutput); err != nil {
		return err
	}
	return validateNetworkShape(name+" value", params.Value, expectedInput, expectedHidden, expectedOutput)
}

// New constructs a Trainer from settings, cfg, and envFactory,
// validating both and sizing every network from envFactory's
// environment: the meta-controller's input size and every sub-policy's
// input size (base observation size plus cfg.NumSubgoals — see
// augmentObservation) come from env.ObservationSize(), and every
// sub-policy's output size comes from env.ActionSpace(). If initial is
// non-nil, every network resumes from its given Params (validated
// against the sizes above) instead of a fresh Xavier/Glorot
// initialization — see InitialParams and LoadFile. The resulting
// Trainer collects rollouts in parallel across settings.Workers
// goroutines, rebuilding an environment per episode; see
// NewWithPersistentEnv for a long-lived-environment alternative.
func New(settings config.Settings, cfg Config, envFactory reinforce.EnvFactory, initial *InitialParams) (*Trainer, error) {
	if err := settings.Validate(); err != nil {
		return nil, err
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	initRNG := reinforce.WorkerRNG(settings.Seed, 0, initWorkerIndex)

	env, err := envFactory(initRNG)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: constructing environment: %w", err)
	}

	trainer, err := newTrainer(settings, cfg, env, initRNG, initial)
	if err != nil {
		return nil, err
	}
	trainer.envFactory = envFactory
	return trainer, nil
}

// NewWithPersistentEnv constructs a Trainer exactly like New, except it
// builds one environment, once, via persistentFactory, and reuses it
// across every episode of every epoch (collectRolloutsSequential resets
// it between episodes instead of rebuilding it), rather than rebuilding
// a fresh one per episode. Rollout collection through this Trainer runs
// sequentially on the calling goroutine rather than across
// settings.Workers goroutines, mirroring pkg/ppo.Trainer's own
// NewWithPersistentEnv exactly.
func NewWithPersistentEnv(settings config.Settings, cfg Config, persistentFactory reinforce.PersistentEnvFactory, initial *InitialParams) (*Trainer, error) {
	if err := settings.Validate(); err != nil {
		return nil, err
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	initRNG := reinforce.WorkerRNG(settings.Seed, 0, initWorkerIndex)

	env, err := persistentFactory(initRNG)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: constructing persistent environment: %w", err)
	}

	trainer, err := newTrainer(settings, cfg, env, initRNG, initial)
	if err != nil {
		return nil, err
	}
	trainer.persistentEnv = env
	return trainer, nil
}

// NewWithPersistentEnvPool constructs a Trainer exactly like
// NewWithPersistentEnv, except it drives N already-constructed,
// long-lived environments (envs) concurrently with each other instead
// of exactly one sequentially, mirroring pkg/ppo.Trainer's own
// NewWithPersistentEnvPool exactly (including envs' lifecycle staying
// the caller's responsibility).
func NewWithPersistentEnvPool(settings config.Settings, cfg Config, envs []rl.Environment, initial *InitialParams) (*Trainer, error) {
	if len(envs) == 0 {
		return nil, fmt.Errorf("hierarchical: envs must contain at least one environment")
	}
	if err := settings.Validate(); err != nil {
		return nil, err
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	initRNG := reinforce.WorkerRNG(settings.Seed, 0, initWorkerIndex)

	trainer, err := newTrainer(settings, cfg, envs[0], initRNG, initial)
	if err != nil {
		return nil, err
	}
	trainer.persistentEnvs = envs
	return trainer, nil
}

// newTrainer builds the params/networks/optimizers shared by New,
// NewWithPersistentEnv, and NewWithPersistentEnvPool from an
// already-constructed env, used only here to read
// ObservationSize()/ActionSpace() (and, for a non-nil initial, to
// validate against it) — mirroring pkg/ppo.Trainer's own newTrainer.
func newTrainer(settings config.Settings, cfg Config, env rl.Environment, initRNG *rand.Rand, initial *InitialParams) (*Trainer, error) {
	if initial != nil {
		if err := validateInitialParams(initial, cfg); err != nil {
			return nil, err
		}
	}

	var metaParams *ppo.ActorCriticParams
	if initial != nil {
		metaParams = initial.Meta
		if err := validateActorCriticShape("meta-controller", metaParams, env.ObservationSize(), cfg.MetaHiddenSize, cfg.NumSubgoals); err != nil {
			return nil, err
		}
		if err := cfg.checkLayout("meta-controller", metaParams.Policy.Layout()); err != nil {
			return nil, err
		}
	} else {
		policy, err := cfg.newNetwork(initRNG, env.ObservationSize(), cfg.MetaHiddenSize, cfg.NumSubgoals, cfg.MetaNumHiddenLayers)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: meta-controller: %w", err)
		}
		value, err := cfg.newNetwork(initRNG, env.ObservationSize(), cfg.MetaHiddenSize, cfg.NumSubgoals, cfg.MetaNumHiddenLayers)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: meta-controller: %w", err)
		}
		metaParams = &ppo.ActorCriticParams{Policy: policy, Value: value}
	}
	metaNetwork, err := ppo.NewTrainingNetwork(metaParams.Policy, metaParams.Value, lossConfigFrom(settings))
	if err != nil {
		return nil, fmt.Errorf("hierarchical: building meta-controller training network: %w", err)
	}

	subParams := make(map[Subgoal]*ppo.ActorCriticParams, cfg.NumSubgoals)
	subNetworks := make(map[Subgoal]*ppo.TrainingNetwork, cfg.NumSubgoals)
	subAdams := make(map[Subgoal]*actorcritic.Adam, cfg.NumSubgoals)
	for i := range cfg.NumSubgoals {
		subgoal := Subgoal(i)

		var params *ppo.ActorCriticParams
		if initial != nil {
			params = initial.Subs[subgoal]
			if err := validateActorCriticShape(fmt.Sprintf("sub-policy %d", subgoal), params, env.ObservationSize()+cfg.NumSubgoals, cfg.SubHiddenSize, env.ActionSpace()); err != nil {
				return nil, err
			}
			if err := cfg.checkLayout(fmt.Sprintf("sub-policy %d", subgoal), params.Policy.Layout()); err != nil {
				return nil, err
			}
		} else {
			policy, err := cfg.newNetwork(initRNG, env.ObservationSize()+cfg.NumSubgoals, cfg.SubHiddenSize, env.ActionSpace(), cfg.SubNumHiddenLayers)
			if err != nil {
				return nil, fmt.Errorf("hierarchical: sub-policy %d: %w", subgoal, err)
			}
			value, err := cfg.newNetwork(initRNG, env.ObservationSize()+cfg.NumSubgoals, cfg.SubHiddenSize, env.ActionSpace(), cfg.SubNumHiddenLayers)
			if err != nil {
				return nil, fmt.Errorf("hierarchical: sub-policy %d: %w", subgoal, err)
			}
			params = &ppo.ActorCriticParams{Policy: policy, Value: value}
		}

		network, err := ppo.NewTrainingNetwork(params.Policy, params.Value, lossConfigFrom(settings))
		if err != nil {
			return nil, fmt.Errorf("hierarchical: building sub-policy training network for subgoal %d: %w", subgoal, err)
		}

		subParams[subgoal] = params
		subNetworks[subgoal] = network
		subAdams[subgoal] = actorcritic.NewAdamWithGradClip(network.Parameters(), cfg.SubLearningRate, settings.MaxGradNorm)
	}

	return &Trainer{
		settings:    settings,
		cfg:         cfg,
		metaParams:  metaParams,
		metaNetwork: metaNetwork,
		metaAdam:    actorcritic.NewAdamWithGradClip(metaNetwork.Parameters(), cfg.MetaLearningRate, settings.MaxGradNorm),
		subParams:   subParams,
		subNetworks: subNetworks,
		subAdams:    subAdams,
	}, nil
}

// RunEpoch runs one full hierarchical training epoch: collect
// settings.RolloutSize episodes in parallel, then run GAE-then-PPO-clip
// shuffled-minibatch Adam updates on the meta-controller (pooling every
// meta-transition across the batch) and on each subgoal (pooling only
// the segments where that subgoal was active across the batch).
// PolicyLoss through ValueGradientNorm in the returned EpochStats are
// pooled across every one of those streams' minibatches into one
// running total — see EpochStats' own doc comment.
func (tr *Trainer) RunEpoch(ctx context.Context, epoch int) (EpochStats, error) {
	rollouts, err := tr.collectRollouts(ctx, epoch)
	if err != nil {
		return EpochStats{}, err
	}

	cfg := lossConfigFrom(tr.settings)
	var diagnostics ppo.EpochDiagnostics
	var rawAdvantages []float32

	metaRollouts := make([]*ppo.Rollout, len(rollouts))
	for i, r := range rollouts {
		metaRollouts[i] = r.MetaRollout
	}
	metaScored := scoreRollouts(metaRollouts, tr.settings.Gamma, tr.settings.GAELambda)
	metaSteps := flattenScoredRollouts(metaScored)
	for _, s := range metaScored {
		rawAdvantages = append(rawAdvantages, s.Advantages...)
	}
	normalizeAdvantages(metaSteps)
	metaShuffleRNG := reinforce.WorkerRNG(tr.settings.Seed, epoch, metaShuffleWorkerIndex)
	metaUpdateCount := trainNetwork(tr.metaParams, tr.metaNetwork, tr.metaAdam, metaSteps, cfg, tr.settings, metaShuffleRNG, &diagnostics)

	sampleCount := len(metaSteps)
	subUpdateCounts := make(map[Subgoal]int, tr.cfg.NumSubgoals)
	for i := range tr.cfg.NumSubgoals {
		subgoal := Subgoal(i)

		var segments []*ppo.Rollout
		for _, r := range rollouts {
			segments = append(segments, r.SubRollouts[subgoal]...)
		}
		if len(segments) == 0 {
			continue
		}

		scored := scoreRollouts(segments, tr.settings.Gamma, tr.settings.GAELambda)
		steps := flattenScoredRollouts(scored)
		for _, s := range scored {
			rawAdvantages = append(rawAdvantages, s.Advantages...)
		}
		normalizeAdvantages(steps)

		shuffleRNG := reinforce.WorkerRNG(tr.settings.Seed, epoch, subShuffleWorkerIndex(subgoal))
		subUpdateCounts[subgoal] = trainNetwork(tr.subParams[subgoal], tr.subNetworks[subgoal], tr.subAdams[subgoal], steps, cfg, tr.settings, shuffleRNG, &diagnostics)
		sampleCount += len(steps)
	}

	var returnSum float32
	for _, s := range metaScored {
		if len(s.Returns) > 0 {
			returnSum += s.Returns[0]
		}
	}

	policyLoss, valueLoss, entropy, gradientNorm, appliedNorm, policyGradientNorm, valueGradientNorm := diagnostics.Averages()
	advantageMean, advantageStd, advantageMin, advantageMax := ppo.FinishAdvantageStats(rawAdvantages)

	return EpochStats{
		Epoch:               epoch,
		AverageReturn:       returnSum / float32(len(metaScored)),
		SampleCount:         sampleCount,
		MetaUpdateCount:     metaUpdateCount,
		SubUpdateCounts:     subUpdateCounts,
		PolicyLoss:          policyLoss,
		ValueLoss:           valueLoss,
		Entropy:             entropy,
		AdvantageMean:       advantageMean,
		AdvantageStd:        advantageStd,
		AdvantageMin:        advantageMin,
		AdvantageMax:        advantageMax,
		GradientNorm:        gradientNorm,
		AppliedGradientNorm: appliedNorm,
		PolicyGradientNorm:  policyGradientNorm,
		ValueGradientNorm:   valueGradientNorm,
	}, nil
}

// collectRollouts collects settings.RolloutSize hierarchical episodes
// this epoch, dispatching to collectRolloutsPool if tr was built via
// NewWithPersistentEnvPool, collectRolloutsSequential if tr was built
// via NewWithPersistentEnv, or collectRolloutsParallel (the original,
// per-episode-construction path) otherwise — mirroring
// pkg/ppo.Trainer.collectRollouts exactly.
func (tr *Trainer) collectRollouts(ctx context.Context, epoch int) ([]*HierarchicalRollout, error) {
	if len(tr.persistentEnvs) > 0 {
		return tr.collectRolloutsPool(ctx, epoch)
	}
	if tr.persistentEnv != nil {
		return tr.collectRolloutsSequential(ctx, epoch)
	}
	return tr.collectRolloutsParallel(ctx, epoch)
}

// collectRolloutsParallel collects settings.RolloutSize hierarchical
// episodes in parallel, bounded to settings.Workers concurrent
// goroutines, mirroring pkg/ppo.Trainer.collectRolloutsParallel's
// structure.
func (tr *Trainer) collectRolloutsParallel(ctx context.Context, epoch int) ([]*HierarchicalRollout, error) {
	rollouts := make([]*HierarchicalRollout, tr.settings.RolloutSize)
	errs := make([]error, tr.settings.RolloutSize)

	var wg sync.WaitGroup
	semaphore := make(chan struct{}, tr.settings.Workers)

	for i := range tr.settings.RolloutSize {
		wg.Add(1)
		semaphore <- struct{}{}

		go func(index int) {
			defer wg.Done()
			defer func() { <-semaphore }()

			rng := reinforce.WorkerRNG(tr.settings.Seed, epoch, index)
			rollout, err := collectHierarchicalTrajectory(ctx, tr.metaParams, tr.subParams, tr.cfg, tr.envFactory, tr.settings.EpisodeLen, rng)
			rollouts[index] = rollout
			errs[index] = err
		}(i)
	}
	wg.Wait()

	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return rollouts, nil
}

// collectRolloutsSequential collects settings.RolloutSize hierarchical
// episodes one at a time, on the calling goroutine, against
// tr.persistentEnv, mirroring pkg/ppo.Trainer.collectRolloutsSequential
// exactly.
func (tr *Trainer) collectRolloutsSequential(ctx context.Context, epoch int) ([]*HierarchicalRollout, error) {
	rollouts := make([]*HierarchicalRollout, tr.settings.RolloutSize)
	for i := range tr.settings.RolloutSize {
		rng := reinforce.WorkerRNG(tr.settings.Seed, epoch, i)
		rollout, err := collectHierarchicalTrajectoryFromEnv(ctx, tr.metaParams, tr.subParams, tr.cfg, tr.persistentEnv, tr.settings.EpisodeLen, rng)
		if err != nil {
			return nil, err
		}
		rollouts[i] = rollout
	}
	return rollouts, nil
}

// collectRolloutsPool collects settings.RolloutSize hierarchical
// episodes across tr.persistentEnvs, bounded to exactly
// len(tr.persistentEnvs) concurrent goroutines (one per pooled
// environment, for the goroutine's entire lifetime, never shared),
// which claim episode indices from a shared work-stealing queue rather
// than a fixed stripe, mirroring
// pkg/ppo.Trainer.collectRolloutsPool/RecurrentTrainer.collectRecurrentRolloutsPool
// exactly (see either's own doc comment for the live incident that
// motivated the work-stealing design, and why it doesn't affect
// reproducibility).
func (tr *Trainer) collectRolloutsPool(ctx context.Context, epoch int) ([]*HierarchicalRollout, error) {
	n := len(tr.persistentEnvs)
	rollouts := make([]*HierarchicalRollout, tr.settings.RolloutSize)
	errs := make([]error, tr.settings.RolloutSize)

	var nextIndex atomic.Int64
	claim := func() (int, bool) {
		i := int(nextIndex.Add(1)) - 1
		if i >= tr.settings.RolloutSize {
			return 0, false
		}
		return i, true
	}

	var wg sync.WaitGroup
	for worker := 0; worker < n; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			env := tr.persistentEnvs[worker]
			for {
				i, ok := claim()
				if !ok {
					return
				}
				rng := reinforce.WorkerRNG(tr.settings.Seed, epoch, i)
				rollout, err := collectHierarchicalTrajectoryFromEnv(ctx, tr.metaParams, tr.subParams, tr.cfg, env, tr.settings.EpisodeLen, rng)
				if err != nil {
					errs[i] = err
					return
				}
				rollouts[i] = rollout
			}
		}(worker)
	}
	wg.Wait()

	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return rollouts, nil
}

// trainNetwork runs settings.PPOEpochs shuffled-minibatch Adam update
// passes over steps against network/adam, observing every step and
// update into diagnostics, and returns the number of Adam.Step calls
// applied — mirroring pkg/ppo.Trainer.RunEpoch's minibatch loop exactly
// (duplicated here because pkg/ppo.Trainer's own version is a private
// method tied to its own single network/optimizer fields, not reusable
// across packages). params' Policy/Value are locked around each
// minibatch (see docs/plans/09-concurrency-safe-live-inference.md),
// mirroring pkg/ppo.Trainer.RunEpoch's own locking around
// trainOnMinibatch exactly.
func trainNetwork(params *ppo.ActorCriticParams, network *ppo.TrainingNetwork, adam *actorcritic.Adam, steps []trainingStep, cfg ppo.LossConfig, settings config.Settings, shuffleRNG *rand.Rand, diagnostics *ppo.EpochDiagnostics) int {
	updateCount := 0
	for range settings.PPOEpochs {
		shuffleRNG.Shuffle(len(steps), func(i, j int) {
			steps[i], steps[j] = steps[j], steps[i]
		})

		for start := 0; start < len(steps); start += settings.MinibatchSize {
			end := min(start+settings.MinibatchSize, len(steps))
			params.Policy.Lock()
			params.Value.Lock()
			trainOnMinibatch(network, adam, steps[start:end], cfg, diagnostics)
			params.Value.Unlock()
			params.Policy.Unlock()
			updateCount++
		}
	}
	return updateCount
}

// trainOnMinibatch replays every step in minibatch through network
// sequentially, accumulating gradients in a single combined
// Forward/Backward pass per step, observing each into diagnostics, then
// applies one Adam step averaged over len(minibatch) — mirroring
// pkg/ppo.Trainer.trainOnMinibatch exactly, now that network really is
// split into independent PolicyActor/ValueActor branches (see
// ppo.TrainingNetwork's own doc comment for why that split is what lets
// ObjectiveGradientNorm read each branch's exact contribution off one
// combined pass).
func trainOnMinibatch(network *ppo.TrainingNetwork, adam *actorcritic.Adam, minibatch []trainingStep, cfg ppo.LossConfig, diagnostics *ppo.EpochDiagnostics) {
	if len(minibatch) == 0 {
		return
	}

	network.ZeroGrad()
	for _, step := range minibatch {
		network.SetInput(step.Observation.Values, step.Mask)
		network.SetStep(step.Action, step.OldLogProb, step.Advantage, step.Return)

		network.Graph.Forward()
		diagnostics.ObserveStep(network.PolicyActor.PolicyOutput.Val.Data, network.ValueActor.ValueOutput.Val.Data[0], step.OldLogProb, step.Advantage, step.Return, step.Action, cfg)
		network.Graph.Backward()
	}

	policyGradientNorm := ppo.ObjectiveGradientNorm(network.PolicyActor.Parameters(), len(minibatch))
	valueGradientNorm := ppo.ObjectiveGradientNorm(network.ValueActor.Parameters(), len(minibatch))

	diagnostics.ObserveUpdate(adam.GradientNorm(len(minibatch)), adam.AppliedGradientNorm(len(minibatch)), policyGradientNorm, valueGradientNorm)
	adam.Step(len(minibatch))
}

// Params exposes the meta-controller's and every sub-policy's current
// parameters, e.g. to save a checkpoint (see Trainer.Save/SaveFile)
// after training so a later session can resume from it via New's
// initial parameter.
func (tr *Trainer) Params() (meta *ppo.ActorCriticParams, subs map[Subgoal]*ppo.ActorCriticParams) {
	return tr.metaParams, tr.subParams
}

// TrainerOptimizerState bundles the meta-controller's and every
// sub-policy's Adam continuation state for checkpointing, mirroring
// pkg/ppo.Trainer.OptimizerState's shape.
type TrainerOptimizerState struct {
	Meta actorcritic.AdamState
	Subs map[Subgoal]actorcritic.AdamState
}

// OptimizerState returns the meta-controller's and every sub-policy's
// current Adam continuation state.
func (tr *Trainer) OptimizerState() TrainerOptimizerState {
	subs := make(map[Subgoal]actorcritic.AdamState, len(tr.subAdams))
	for subgoal, adam := range tr.subAdams {
		subs[subgoal] = adam.State()
	}
	return TrainerOptimizerState{Meta: tr.metaAdam.State(), Subs: subs}
}

// RestoreOptimizerState restores the meta-controller's and every
// sub-policy's Adam moments from a compatible checkpoint.
func (tr *Trainer) RestoreOptimizerState(state TrainerOptimizerState) error {
	if err := tr.metaAdam.RestoreState(state.Meta); err != nil {
		return fmt.Errorf("hierarchical: restoring meta-controller optimizer state: %w", err)
	}
	for i := range tr.cfg.NumSubgoals {
		subgoal := Subgoal(i)
		subState, ok := state.Subs[subgoal]
		if !ok {
			return fmt.Errorf("hierarchical: restoring optimizer state: missing sub-policy state for subgoal %d", subgoal)
		}
		if err := tr.subAdams[subgoal].RestoreState(subState); err != nil {
			return fmt.Errorf("hierarchical: restoring sub-policy %d optimizer state: %w", subgoal, err)
		}
	}
	return nil
}
