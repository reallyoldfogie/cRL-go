package hierarchical

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sync"
	"sync/atomic"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/autograd"
	"github.com/reallyoldfogie/cRL-go/pkg/config"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
)

// RecurrentTrainer is Trainer's recurrent counterpart (see
// docs/plans/21-hierarchical-recurrence-and-configurable-depth.md,
// Part B): a meta-controller and one sub-policy per subgoal, each now an
// independent actorcritic.RecurrentParams/ppo.RecurrentTrainingNetwork
// pair wrapped in its own recurrentStream (split policy/value Adams,
// parallel update-replica networks), trained with chunked
// backprop-through-time exactly like pkg/ppo.RecurrentTrainer trains a
// single flat recurrent policy — see ppo.NewRecurrentTrainingNetwork,
// ppo.ComputeGAE and ppo.ChunkRollout, all reused directly here.
//
// Not a drop-in replacement for Trainer: this is an additive sibling
// (mirroring how pkg/ppo offers both Trainer and RecurrentTrainer as
// separate types rather than one replacing the other), so existing
// non-recurrent callers of New/Trainer are unaffected.
//
// Unlike Trainer's non-recurrent networks before this session's Phase 3
// migration, actorcritic.RecurrentParams was always split into
// independent PolicyTrunk/ValueTrunk/PolicyLSTM/ValueLSTM (see its own
// doc comment) — so bringing this up to pkg/ppo.RecurrentTrainer's full
// feature set here is purely additive, no checkpoint-format break.
type RecurrentTrainer struct {
	settings   config.Settings
	cfg        Config
	envFactory reinforce.EnvFactory

	// persistentEnv/persistentEnvs mirror Trainer's own identically-named
	// fields exactly — at most one of envFactory/persistentEnv/
	// persistentEnvs is ever set.
	persistentEnv  rl.Environment
	persistentEnvs []rl.Environment

	metaParams *actorcritic.RecurrentParams
	metaStream *recurrentStream

	subParams  map[Subgoal]*actorcritic.RecurrentParams
	subStreams map[Subgoal]*recurrentStream

	// rolloutProgress and resumeRollouts support resuming mid-epoch after
	// a crash instead of re-collecting all settings.RolloutSize
	// trajectories from scratch - mirroring
	// pkg/ppo.RecurrentTrainer.SetRolloutProgress/ResumeRollouts exactly.
	rolloutProgress HierarchicalRolloutCollected
	resumeRollouts  []*HierarchicalRecurrentRollout

	// updateProgress supports reporting live progress through an epoch's
	// PPO-update phase, pooled across every stream (meta plus every
	// active subgoal) into one running count/total - see
	// SetUpdateProgress.
	updateProgress MinibatchProgress
}

// recurrentStream bundles one network's (the meta-controller's or one
// sub-policy's) split policy/value optimizers and update-replica
// networks - mirroring what pkg/ppo.RecurrentTrainer holds directly on
// itself (policyAdam, valueAdam, updateReplicas), bundled into its own
// type here since RecurrentTrainer holds one of these per stream (meta
// plus every subgoal) instead of just one.
type recurrentStream struct {
	network        *ppo.RecurrentTrainingNetwork
	policyAdam     *actorcritic.Adam
	valueAdam      *actorcritic.Adam
	updateReplicas []*ppo.RecurrentTrainingNetwork
}

// newRecurrentStream builds one stream's training network, split
// policy/value Adams (each clipped against its own gradient norm via
// settings.MaxGradNorm), and update-replica networks - mirroring
// pkg/ppo.newRecurrentTrainer/newUpdateReplicas exactly, generalized
// over an arbitrary chunkLen/learningRate since the meta-controller and
// each sub-policy use their own of both (see Config's own doc comment).
func newRecurrentStream(params *actorcritic.RecurrentParams, chunkLen int, learningRate float32, settings config.Settings, lossCfg ppo.LossConfig) (*recurrentStream, error) {
	batchSize := ppo.MaxUpdateBatchSize(settings)
	network, err := ppo.NewRecurrentTrainingNetwork(params, chunkLen, batchSize, lossCfg)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: building recurrent training network: %w", err)
	}

	extra := ppo.UpdateWorkerCount(settings) - 1
	replicas := make([]*ppo.RecurrentTrainingNetwork, extra)
	for i := range extra {
		replica, err := ppo.NewRecurrentTrainingNetwork(params, chunkLen, batchSize, lossCfg)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: building update replica network %d: %w", i, err)
		}
		replicas[i] = replica
	}

	return &recurrentStream{
		network:        network,
		policyAdam:     actorcritic.NewAdamWithGradClip(network.Actor.PolicyParameters(), learningRate, settings.MaxGradNorm),
		valueAdam:      actorcritic.NewAdamWithGradClip(network.Actor.ValueParameters(), learningRate, settings.MaxGradNorm),
		updateReplicas: replicas,
	}, nil
}

// HierarchicalRolloutCollected is RecurrentTrainer's rollout-progress
// callback, mirroring pkg/ppo.RolloutCollected's own shape - see
// SetRolloutProgress.
type HierarchicalRolloutCollected func(epoch, index int, rollout *HierarchicalRecurrentRollout)

// MinibatchProgress is RecurrentTrainer's update-progress callback,
// mirroring pkg/ppo.MinibatchProgress's own shape - see
// SetUpdateProgress.
type MinibatchProgress func(epoch, completed, total int)

// SetUpdateProgress registers fn to be called once after each
// minibatch Adam update completes during RunEpoch's PPO-update phase -
// completed/total are pooled across every stream (the meta-controller's
// and every active subgoal's minibatches this epoch), mirroring
// pkg/ppo.RecurrentTrainer.SetUpdateProgress's own doc comment.
func (tr *RecurrentTrainer) SetUpdateProgress(fn MinibatchProgress) {
	tr.updateProgress = fn
}

// SetRolloutProgress registers fn to be called once for each freshly
// collected trajectory this epoch (never for one supplied via
// ResumeRollouts) - mirroring
// pkg/ppo.RecurrentTrainer.SetRolloutProgress's own doc comment.
func (tr *RecurrentTrainer) SetRolloutProgress(fn HierarchicalRolloutCollected) {
	tr.rolloutProgress = fn
}

// ResumeRollouts supplies the next call to RunEpoch's already-collected
// trajectories (nil for any not yet collected) to resume from - see
// pkg/ppo.RecurrentTrainer.ResumeRollouts's own doc comment, which this
// otherwise matches exactly.
func (tr *RecurrentTrainer) ResumeRollouts(rollouts []*HierarchicalRecurrentRollout) {
	if len(rollouts) != tr.settings.RolloutSize {
		panic(fmt.Sprintf("hierarchical: ResumeRollouts got %d entries, want exactly RolloutSize=%d", len(rollouts), tr.settings.RolloutSize))
	}
	tr.resumeRollouts = rollouts
}

// takeResume clears and returns tr.resumeRollouts - see ResumeRollouts'
// own doc comment for why this is consumed exactly once.
func (tr *RecurrentTrainer) takeResume() []*HierarchicalRecurrentRollout {
	resumed := tr.resumeRollouts
	tr.resumeRollouts = nil
	return resumed
}

// RecurrentInitialParams is InitialParams for a RecurrentTrainer; see its
// own doc comment, which this otherwise matches exactly.
type RecurrentInitialParams struct {
	Meta *actorcritic.RecurrentParams
	Subs map[Subgoal]*actorcritic.RecurrentParams
}

// validateRecurrentInitialParams mirrors validateInitialParams for
// RecurrentInitialParams.
func validateRecurrentInitialParams(initial *RecurrentInitialParams, cfg Config) error {
	if initial.Meta == nil {
		return fmt.Errorf("hierarchical: initial recurrent params: meta-controller params must not be nil")
	}
	if len(initial.Subs) != cfg.NumSubgoals {
		return fmt.Errorf(
			"hierarchical: initial recurrent params: have %d sub-policy params, want %d (Config.NumSubgoals)",
			len(initial.Subs), cfg.NumSubgoals,
		)
	}
	for i := range cfg.NumSubgoals {
		if initial.Subs[Subgoal(i)] == nil {
			return fmt.Errorf("hierarchical: initial recurrent params: missing sub-policy params for subgoal %d", i)
		}
	}
	return nil
}

// validateRecurrentNetworkShape mirrors validateNetworkShape for
// actorcritic.RecurrentParams.
func validateRecurrentNetworkShape(name string, params *actorcritic.RecurrentParams, expectedInput, expectedHidden, expectedOutput int) error {
	if params.InputSize() != expectedInput {
		return fmt.Errorf(
			"hierarchical: %s initial recurrent params input size %d does not match expected %d",
			name, params.InputSize(), expectedInput,
		)
	}
	if params.HiddenSize() != expectedHidden {
		return fmt.Errorf(
			"hierarchical: %s initial recurrent params hidden size %d does not match expected %d",
			name, params.HiddenSize(), expectedHidden,
		)
	}
	if params.OutputSize() != expectedOutput {
		return fmt.Errorf(
			"hierarchical: %s initial recurrent params output size %d does not match expected %d",
			name, params.OutputSize(), expectedOutput,
		)
	}
	return nil
}

// NewRecurrent constructs a RecurrentTrainer, mirroring New's own
// validation and sizing (settings, cfg, every network's input/hidden/
// output sizes from envFactory's environment) with one additional
// requirement: cfg.MetaChunkLen must be positive (every sub-policy's
// chunk length is instead always cfg.SubgoalInterval - see Config's own
// doc comment - so it needs no separate validation here beyond
// cfg.Validate's existing cfg.SubgoalInterval > 0 check). If initial is
// non-nil, every network resumes from its given RecurrentParams instead
// of a fresh initialization - see RecurrentInitialParams and
// RecurrentLoadFile. Collects rollouts in parallel across
// settings.Workers goroutines, rebuilding an environment per episode;
// see NewRecurrentWithPersistentEnv for a long-lived-environment
// alternative.
func NewRecurrent(settings config.Settings, cfg Config, envFactory reinforce.EnvFactory, initial *RecurrentInitialParams) (*RecurrentTrainer, error) {
	if err := settings.Validate(); err != nil {
		return nil, err
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if cfg.MetaChunkLen <= 0 {
		return nil, fmt.Errorf("hierarchical: cfg.MetaChunkLen must be positive for NewRecurrent, got %d", cfg.MetaChunkLen)
	}

	initRNG := reinforce.WorkerRNG(settings.Seed, 0, initWorkerIndex)

	env, err := envFactory(initRNG)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: constructing environment: %w", err)
	}

	trainer, err := newRecurrentTrainer(settings, cfg, env, initRNG, initial)
	if err != nil {
		return nil, err
	}
	trainer.envFactory = envFactory
	return trainer, nil
}

// NewRecurrentWithPersistentEnv constructs a RecurrentTrainer exactly
// like NewRecurrent, except it builds one environment, once, via
// persistentFactory, and reuses it across every episode of every epoch
// (collectRolloutsSequential resets it between episodes instead of
// rebuilding it) - mirroring Trainer.NewWithPersistentEnv/
// pkg/ppo.NewRecurrentWithPersistentEnv exactly.
func NewRecurrentWithPersistentEnv(settings config.Settings, cfg Config, persistentFactory reinforce.PersistentEnvFactory, initial *RecurrentInitialParams) (*RecurrentTrainer, error) {
	if err := settings.Validate(); err != nil {
		return nil, err
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if cfg.MetaChunkLen <= 0 {
		return nil, fmt.Errorf("hierarchical: cfg.MetaChunkLen must be positive for NewRecurrentWithPersistentEnv, got %d", cfg.MetaChunkLen)
	}

	initRNG := reinforce.WorkerRNG(settings.Seed, 0, initWorkerIndex)

	env, err := persistentFactory(initRNG)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: constructing persistent environment: %w", err)
	}

	trainer, err := newRecurrentTrainer(settings, cfg, env, initRNG, initial)
	if err != nil {
		return nil, err
	}
	trainer.persistentEnv = env
	return trainer, nil
}

// NewRecurrentWithPersistentEnvPool constructs a RecurrentTrainer
// exactly like NewRecurrentWithPersistentEnv, except it drives N
// already-constructed, long-lived environments (envs) concurrently with
// each other instead of exactly one sequentially - mirroring
// Trainer.NewWithPersistentEnvPool exactly.
func NewRecurrentWithPersistentEnvPool(settings config.Settings, cfg Config, envs []rl.Environment, initial *RecurrentInitialParams) (*RecurrentTrainer, error) {
	if len(envs) == 0 {
		return nil, fmt.Errorf("hierarchical: envs must contain at least one environment")
	}
	if err := settings.Validate(); err != nil {
		return nil, err
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if cfg.MetaChunkLen <= 0 {
		return nil, fmt.Errorf("hierarchical: cfg.MetaChunkLen must be positive for NewRecurrentWithPersistentEnvPool, got %d", cfg.MetaChunkLen)
	}

	initRNG := reinforce.WorkerRNG(settings.Seed, 0, initWorkerIndex)

	trainer, err := newRecurrentTrainer(settings, cfg, envs[0], initRNG, initial)
	if err != nil {
		return nil, err
	}
	trainer.persistentEnvs = envs
	return trainer, nil
}

// newRecurrentTrainer builds the params/streams shared by NewRecurrent,
// NewRecurrentWithPersistentEnv, and NewRecurrentWithPersistentEnvPool
// from an already-constructed env - mirroring newTrainer (trainer.go)
// exactly.
func newRecurrentTrainer(settings config.Settings, cfg Config, env rl.Environment, initRNG *rand.Rand, initial *RecurrentInitialParams) (*RecurrentTrainer, error) {
	if initial != nil {
		if err := validateRecurrentInitialParams(initial, cfg); err != nil {
			return nil, err
		}
	}

	lossCfg := lossConfigFrom(settings)

	var metaParams *actorcritic.RecurrentParams
	if initial != nil {
		metaParams = initial.Meta
		if err := validateRecurrentNetworkShape("meta-controller", metaParams, env.ObservationSize(), cfg.MetaHiddenSize, cfg.NumSubgoals); err != nil {
			return nil, err
		}
		if err := cfg.checkLayout("meta-controller", metaParams.PolicyTrunk.Layout()); err != nil {
			return nil, err
		}
	} else {
		var err error
		metaParams, err = cfg.newRecurrentNetwork(initRNG, env.ObservationSize(), cfg.MetaHiddenSize, cfg.NumSubgoals, cfg.MetaNumHiddenLayers)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: meta-controller: %w", err)
		}
	}
	metaStream, err := newRecurrentStream(metaParams, cfg.MetaChunkLen, cfg.MetaLearningRate, settings, lossCfg)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: building meta-controller recurrent training network: %w", err)
	}

	subParams := make(map[Subgoal]*actorcritic.RecurrentParams, cfg.NumSubgoals)
	subStreams := make(map[Subgoal]*recurrentStream, cfg.NumSubgoals)
	for i := range cfg.NumSubgoals {
		subgoal := Subgoal(i)

		var params *actorcritic.RecurrentParams
		if initial != nil {
			params = initial.Subs[subgoal]
			if err := validateRecurrentNetworkShape(fmt.Sprintf("sub-policy %d", subgoal), params, env.ObservationSize()+cfg.NumSubgoals, cfg.SubHiddenSize, env.ActionSpace()); err != nil {
				return nil, err
			}
			if err := cfg.checkLayout(fmt.Sprintf("sub-policy %d", subgoal), params.PolicyTrunk.Layout()); err != nil {
				return nil, err
			}
		} else {
			var err error
			params, err = cfg.newRecurrentNetwork(initRNG, env.ObservationSize()+cfg.NumSubgoals, cfg.SubHiddenSize, env.ActionSpace(), cfg.SubNumHiddenLayers)
			if err != nil {
				return nil, fmt.Errorf("hierarchical: sub-policy %d: %w", subgoal, err)
			}
		}

		stream, err := newRecurrentStream(params, cfg.SubgoalInterval, cfg.SubLearningRate, settings, lossCfg)
		if err != nil {
			return nil, fmt.Errorf("hierarchical: building sub-policy recurrent training network for subgoal %d: %w", subgoal, err)
		}

		subParams[subgoal] = params
		subStreams[subgoal] = stream
	}

	return &RecurrentTrainer{
		settings:   settings,
		cfg:        cfg,
		metaParams: metaParams,
		metaStream: metaStream,
		subParams:  subParams,
		subStreams: subStreams,
	}, nil
}

// RunEpoch runs one full recurrent hierarchical training epoch: collect
// settings.RolloutSize episodes, then run GAE-then-PPO-clip
// shuffled-minibatch, chunked-BPTT Adam updates on the meta-controller
// (pooling every meta-transition across the batch) and on each subgoal
// (pooling only the segments where that subgoal was active across the
// batch) - mirroring Trainer.RunEpoch's own doc comment, with chunking
// in place of per-step training. PolicyLoss through ValueGradientNorm in
// the returned EpochStats are pooled across every stream's minibatches
// into one running total, exactly like Trainer.RunEpoch's own.
func (tr *RecurrentTrainer) RunEpoch(ctx context.Context, epoch int) (EpochStats, error) {
	rollouts, err := tr.collectRollouts(ctx, epoch)
	if err != nil {
		return EpochStats{}, err
	}

	cfg := lossConfigFrom(tr.settings)
	var diagnostics ppo.EpochDiagnostics
	var rawAdvantages []float32

	var metaChunks []ppo.RecurrentChunk
	var returnSum float32
	for _, r := range rollouts {
		advantages, returns := ppo.ComputeGAE(r.MetaRollout.Rollout, tr.settings.Gamma, tr.settings.GAELambda)
		rawAdvantages = append(rawAdvantages, advantages...)
		metaChunks = append(metaChunks, ppo.ChunkRollout(r.MetaRollout, advantages, returns, tr.cfg.MetaChunkLen, tr.metaParams.InputSize())...)
		if len(returns) > 0 {
			returnSum += returns[0]
		}
	}
	ppo.NormalizeRecurrentAdvantages(metaChunks)

	type subWork struct {
		subgoal Subgoal
		chunks  []ppo.RecurrentChunk
	}
	var subWorks []subWork
	for i := range tr.cfg.NumSubgoals {
		subgoal := Subgoal(i)

		var segments []*ppo.RecurrentRollout
		for _, r := range rollouts {
			segments = append(segments, r.SubRollouts[subgoal]...)
		}
		if len(segments) == 0 {
			continue
		}

		var chunks []ppo.RecurrentChunk
		for _, segment := range segments {
			advantages, returns := ppo.ComputeGAE(segment.Rollout, tr.settings.Gamma, tr.settings.GAELambda)
			rawAdvantages = append(rawAdvantages, advantages...)
			chunks = append(chunks, ppo.ChunkRollout(segment, advantages, returns, tr.cfg.SubgoalInterval, tr.subParams[subgoal].InputSize())...)
		}
		ppo.NormalizeRecurrentAdvantages(chunks)
		subWorks = append(subWorks, subWork{subgoal: subgoal, chunks: chunks})
	}

	// Known before the update phase starts, summed across every stream
	// trained this epoch, mirroring
	// pkg/ppo.RecurrentTrainer.RunEpoch's own minibatchesPerPass/
	// totalMinibatches.
	minibatchesInPass := func(n int) int {
		if n == 0 || tr.settings.MinibatchSize <= 0 {
			return 0
		}
		return (n + tr.settings.MinibatchSize - 1) / tr.settings.MinibatchSize
	}
	totalMinibatches := tr.settings.PPOEpochs * minibatchesInPass(len(metaChunks))
	for _, w := range subWorks {
		totalMinibatches += tr.settings.PPOEpochs * minibatchesInPass(len(w.chunks))
	}

	updateCount := 0
	progress := func() {
		updateCount++
		if tr.updateProgress != nil {
			tr.updateProgress(epoch, updateCount, totalMinibatches)
		}
	}

	metaShuffleRNG := reinforce.WorkerRNG(tr.settings.Seed, epoch, metaShuffleWorkerIndex)
	metaUpdateCount := trainRecurrentStream(tr.metaParams, tr.metaStream, metaChunks, cfg, tr.settings, metaShuffleRNG, &diagnostics, progress)

	sampleCount := ppo.RecurrentRealStepCount(metaChunks)
	subUpdateCounts := make(map[Subgoal]int, tr.cfg.NumSubgoals)
	for _, w := range subWorks {
		shuffleRNG := reinforce.WorkerRNG(tr.settings.Seed, epoch, subShuffleWorkerIndex(w.subgoal))
		subUpdateCounts[w.subgoal] = trainRecurrentStream(tr.subParams[w.subgoal], tr.subStreams[w.subgoal], w.chunks, cfg, tr.settings, shuffleRNG, &diagnostics, progress)
		sampleCount += ppo.RecurrentRealStepCount(w.chunks)
	}

	var returnDivisor int
	if len(rollouts) > 0 {
		returnDivisor = len(rollouts)
	} else {
		returnDivisor = 1
	}

	policyLoss, valueLoss, entropy, gradientNorm, appliedNorm, policyGradientNorm, valueGradientNorm := diagnostics.Averages()
	advantageMean, advantageStd, advantageMin, advantageMax := ppo.FinishAdvantageStats(rawAdvantages)

	return EpochStats{
		Epoch:               epoch,
		AverageReturn:       returnSum / float32(returnDivisor),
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

// collectRollouts collects settings.RolloutSize recurrent hierarchical
// episodes this epoch, dispatching to collectRolloutsPool if tr was
// built via NewRecurrentWithPersistentEnvPool, collectRolloutsSequential
// if tr was built via NewRecurrentWithPersistentEnv, or
// collectRolloutsParallel (the original, per-episode-construction path)
// otherwise - mirroring Trainer.collectRollouts exactly.
func (tr *RecurrentTrainer) collectRollouts(ctx context.Context, epoch int) ([]*HierarchicalRecurrentRollout, error) {
	if len(tr.persistentEnvs) > 0 {
		return tr.collectRolloutsPool(ctx, epoch)
	}
	if tr.persistentEnv != nil {
		return tr.collectRolloutsSequential(ctx, epoch)
	}
	return tr.collectRolloutsParallel(ctx, epoch)
}

// collectRolloutsParallel collects settings.RolloutSize recurrent
// hierarchical episodes in parallel, bounded to settings.Workers
// concurrent goroutines, mirroring Trainer.collectRolloutsParallel
// exactly but calling collectHierarchicalRecurrentTrajectory. Slots
// already supplied via ResumeRollouts are left as-is rather than
// re-collected - see SetRolloutProgress's own doc comment.
func (tr *RecurrentTrainer) collectRolloutsParallel(ctx context.Context, epoch int) ([]*HierarchicalRecurrentRollout, error) {
	rollouts := make([]*HierarchicalRecurrentRollout, tr.settings.RolloutSize)
	copy(rollouts, tr.takeResume())
	errs := make([]error, tr.settings.RolloutSize)

	var wg sync.WaitGroup
	semaphore := make(chan struct{}, tr.settings.Workers)

	for i := range tr.settings.RolloutSize {
		if rollouts[i] != nil {
			continue
		}
		wg.Add(1)
		semaphore <- struct{}{}

		go func(index int) {
			defer wg.Done()
			defer func() { <-semaphore }()

			rng := reinforce.WorkerRNG(tr.settings.Seed, epoch, index)
			rollout, err := collectHierarchicalRecurrentTrajectory(ctx, tr.metaParams, tr.subParams, tr.cfg, tr.envFactory, tr.settings.EpisodeLen, rng)
			rollouts[index] = rollout
			errs[index] = err
			if err == nil && tr.rolloutProgress != nil {
				tr.rolloutProgress(epoch, index, rollout)
			}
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

// collectRolloutsSequential collects settings.RolloutSize recurrent
// hierarchical episodes one at a time, on the calling goroutine, against
// tr.persistentEnv - mirroring Trainer.collectRolloutsSequential
// exactly, calling collectHierarchicalRecurrentTrajectoryFromEnv. Slots
// already supplied via ResumeRollouts are left as-is rather than
// re-collected - see SetRolloutProgress's own doc comment.
func (tr *RecurrentTrainer) collectRolloutsSequential(ctx context.Context, epoch int) ([]*HierarchicalRecurrentRollout, error) {
	rollouts := make([]*HierarchicalRecurrentRollout, tr.settings.RolloutSize)
	copy(rollouts, tr.takeResume())
	for i := range tr.settings.RolloutSize {
		if rollouts[i] != nil {
			continue
		}
		rng := reinforce.WorkerRNG(tr.settings.Seed, epoch, i)
		rollout, err := collectHierarchicalRecurrentTrajectoryFromEnv(ctx, tr.metaParams, tr.subParams, tr.cfg, tr.persistentEnv, tr.settings.EpisodeLen, rng)
		if err != nil {
			return nil, err
		}
		rollouts[i] = rollout
		if tr.rolloutProgress != nil {
			tr.rolloutProgress(epoch, i, rollout)
		}
	}
	return rollouts, nil
}

// collectRolloutsPool collects settings.RolloutSize recurrent
// hierarchical episodes across tr.persistentEnvs, bounded to exactly
// len(tr.persistentEnvs) concurrent goroutines (one per pooled
// environment, for the goroutine's entire lifetime, never shared), which
// claim episode indices from a shared work-stealing queue rather than a
// fixed stripe - mirroring Trainer.collectRolloutsPool exactly (see its
// own doc comment for the live incident that motivated work-stealing,
// and why it doesn't affect reproducibility).
func (tr *RecurrentTrainer) collectRolloutsPool(ctx context.Context, epoch int) ([]*HierarchicalRecurrentRollout, error) {
	n := len(tr.persistentEnvs)
	rollouts := make([]*HierarchicalRecurrentRollout, tr.settings.RolloutSize)
	copy(rollouts, tr.takeResume())
	errs := make([]error, tr.settings.RolloutSize)

	var nextIndex atomic.Int64
	claim := func() (int, bool) {
		for {
			i := int(nextIndex.Add(1)) - 1
			if i >= tr.settings.RolloutSize {
				return 0, false
			}
			if rollouts[i] != nil {
				continue
			}
			return i, true
		}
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
				rollout, err := collectHierarchicalRecurrentTrajectoryFromEnv(ctx, tr.metaParams, tr.subParams, tr.cfg, env, tr.settings.EpisodeLen, rng)
				if err != nil {
					errs[i] = err
					return
				}
				rollouts[i] = rollout
				if tr.rolloutProgress != nil {
					tr.rolloutProgress(epoch, i, rollout)
				}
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

// trainRecurrentStream runs settings.PPOEpochs shuffled-minibatch Adam
// update passes over chunks against stream, calling progress once after
// each minibatch and merging each minibatch's diagnostics into
// diagnostics, and returns the number of minibatch updates applied -
// mirroring trainNetwork (trainer.go)'s own shape, chunked instead of
// per-step. params is locked around each minibatch exactly like
// trainNetwork's own (see its doc comment).
func trainRecurrentStream(params *actorcritic.RecurrentParams, stream *recurrentStream, chunks []ppo.RecurrentChunk, cfg ppo.LossConfig, settings config.Settings, shuffleRNG *rand.Rand, diagnostics *ppo.EpochDiagnostics, progress func()) int {
	updateCount := 0
	for range settings.PPOEpochs {
		shuffleRNG.Shuffle(len(chunks), func(i, j int) {
			chunks[i], chunks[j] = chunks[j], chunks[i]
		})

		for start := 0; start < len(chunks); start += settings.MinibatchSize {
			end := min(start+settings.MinibatchSize, len(chunks))
			params.Lock()
			diagnostics.Add(trainOnChunkMinibatch(stream, chunks[start:end], cfg))
			params.Unlock()
			updateCount++
			progress()
		}
	}
	return updateCount
}

// trainOnChunkMinibatch mirrors
// pkg/ppo.RecurrentTrainer.trainOnChunkMinibatch exactly (duplicated
// here since that method is tied to pkg/ppo's own private fields) -
// splits minibatch's chunks across stream.network and
// stream.updateReplicas (one goroutine per network, each replaying its
// own share sequentially), accumulating gradients from each network's
// own combined (policy + value + entropy) graph. Once every goroutine
// finishes, every replica's gradient is summed into stream.network's
// own (ppo.AddReplicaGradients) before applying an independent Adam step
// to each branch off that combined gradient. Each goroutine observes
// into its own local ppo.EpochDiagnostics (ObserveStep is not safe for
// concurrent calls on one shared instance) and the results are merged
// via Add once every goroutine finishes - see pkg/ppo.EpochDiagnostics.
// Add's own doc comment for why this is exact, not an approximation
// (every observation is still counted exactly once, just not through a
// data race).
func trainOnChunkMinibatch(stream *recurrentStream, minibatch []ppo.RecurrentChunk, cfg ppo.LossConfig) ppo.EpochDiagnostics {
	realSteps := ppo.RecurrentRealStepCount(minibatch)
	if realSteps == 0 {
		return ppo.EpochDiagnostics{}
	}

	networks := make([]*ppo.RecurrentTrainingNetwork, 0, 1+len(stream.updateReplicas))
	networks = append(networks, stream.network)
	networks = append(networks, stream.updateReplicas...)
	shares := ppo.SplitChunksAcross(minibatch, len(networks))

	perWorker := make([]ppo.EpochDiagnostics, len(networks))
	var wg sync.WaitGroup
	for i, network := range networks {
		share := shares[i]
		if len(share) == 0 {
			network.Actor.ZeroGrad()
			continue
		}
		wg.Add(1)
		go func(i int, network *ppo.RecurrentTrainingNetwork, share []ppo.RecurrentChunk) {
			defer wg.Done()
			perWorker[i] = trainNetworkOnChunks(network, share, cfg)
		}(i, network, share)
	}
	wg.Wait()

	var diagnostics ppo.EpochDiagnostics
	for _, d := range perWorker {
		diagnostics.Add(d)
	}

	replicaParams := make([][]*autograd.Var, len(networks)-1)
	for i, replica := range networks[1:] {
		replicaParams[i] = replica.Actor.Parameters()
	}
	ppo.AddReplicaGradients(stream.network.Actor.Parameters(), replicaParams)

	policyGradientNorm := stream.policyAdam.GradientNorm(realSteps)
	valueGradientNorm := stream.valueAdam.GradientNorm(realSteps)
	policyAppliedNorm := stream.policyAdam.AppliedGradientNorm(realSteps)
	valueAppliedNorm := stream.valueAdam.AppliedGradientNorm(realSteps)
	diagnostics.ObserveUpdate(ppo.L2Combine(policyGradientNorm, valueGradientNorm), ppo.L2Combine(policyAppliedNorm, valueAppliedNorm), policyGradientNorm, valueGradientNorm)

	stream.policyAdam.Step(realSteps)
	stream.valueAdam.Step(realSteps)
	return diagnostics
}

// trainNetworkOnChunks is one goroutine's share of trainOnChunkMinibatch
// - mirrors pkg/ppo's identically-purposed unexported function exactly
// (duplicated here for the same reason as trainOnChunkMinibatch).
func trainNetworkOnChunks(network *ppo.RecurrentTrainingNetwork, share []ppo.RecurrentChunk, cfg ppo.LossConfig) ppo.EpochDiagnostics {
	var diagnostics ppo.EpochDiagnostics
	network.Actor.ZeroGrad()

	for start := 0; start < len(share); start += network.BatchSize {
		end := min(start+network.BatchSize, len(share))
		diagnostics.Add(trainChunkBatch(network, share[start:end], cfg))
	}
	return diagnostics
}

// trainChunkBatch mirrors pkg/ppo's own unexported trainBatch exactly:
// every chunk in batch occupies its own graph column (padded out via
// ppo.PaddingChunk if batch is shorter than network.BatchSize), one
// Forward/Backward call trains every column together.
func trainChunkBatch(network *ppo.RecurrentTrainingNetwork, batch []ppo.RecurrentChunk, cfg ppo.LossConfig) ppo.EpochDiagnostics {
	var diagnostics ppo.EpochDiagnostics

	for col, chunk := range batch {
		network.SetSplitChunkColumn(col, chunk.Steps, chunk.PolicyHPrevStart, chunk.PolicyCPrevStart, chunk.ValueHPrevStart, chunk.ValueCPrevStart)
	}
	if len(batch) < network.BatchSize {
		pad := ppo.PaddingChunk(network)
		for col := len(batch); col < network.BatchSize; col++ {
			network.SetSplitChunkColumn(col, pad.Steps, pad.PolicyHPrevStart, pad.PolicyCPrevStart, pad.ValueHPrevStart, pad.ValueCPrevStart)
		}
	}

	network.Graph.Forward()

	outputSize := network.Actor.PolicyOutput[0].Val.Rows
	policyColumn := make([]float32, outputSize)
	for col, chunk := range batch {
		for t, step := range chunk.Steps {
			if !step.Real {
				continue
			}
			network.Actor.PolicyOutput[t].Val.Column(col, policyColumn)
			value := network.Actor.ValueOutput[t].Val.Data[col]
			diagnostics.ObserveStep(policyColumn, value, step.OldLogProb, step.Advantage, step.Return, step.Action, cfg)
		}
	}

	network.Graph.Backward()
	return diagnostics
}

// Params exposes the meta-controller's and every sub-policy's current
// recurrent parameters, mirroring Trainer.Params; e.g. to save a
// checkpoint (see RecurrentTrainer.Save/SaveFile) after training so a
// later session can resume from it via NewRecurrent's initial parameter.
func (tr *RecurrentTrainer) Params() (meta *actorcritic.RecurrentParams, subs map[Subgoal]*actorcritic.RecurrentParams) {
	return tr.metaParams, tr.subParams
}

// RecurrentTrainerOptimizerState bundles the meta-controller's and every
// sub-policy's split policy/value Adam continuation state for
// checkpointing, mirroring pkg/ppo.RecurrentTrainer.OptimizerState's
// shape (each stream's state is its own policy-then-value concatenated
// actorcritic.AdamState).
type RecurrentTrainerOptimizerState struct {
	Meta actorcritic.AdamState
	Subs map[Subgoal]actorcritic.AdamState
}

// OptimizerState returns the meta-controller's and every sub-policy's
// current split-Adam continuation state.
func (tr *RecurrentTrainer) OptimizerState() RecurrentTrainerOptimizerState {
	subs := make(map[Subgoal]actorcritic.AdamState, len(tr.subStreams))
	for subgoal, stream := range tr.subStreams {
		subs[subgoal] = streamOptimizerState(stream)
	}
	return RecurrentTrainerOptimizerState{Meta: streamOptimizerState(tr.metaStream), Subs: subs}
}

// RestoreOptimizerState restores the meta-controller's and every
// sub-policy's split-Adam moments from a compatible checkpoint.
func (tr *RecurrentTrainer) RestoreOptimizerState(state RecurrentTrainerOptimizerState) error {
	if err := restoreStreamOptimizerState(tr.metaStream, state.Meta); err != nil {
		return fmt.Errorf("hierarchical: restoring meta-controller recurrent optimizer state: %w", err)
	}
	for i := range tr.cfg.NumSubgoals {
		subgoal := Subgoal(i)
		subState, ok := state.Subs[subgoal]
		if !ok {
			return fmt.Errorf("hierarchical: restoring recurrent optimizer state: missing sub-policy state for subgoal %d", subgoal)
		}
		if err := restoreStreamOptimizerState(tr.subStreams[subgoal], subState); err != nil {
			return fmt.Errorf("hierarchical: restoring sub-policy %d recurrent optimizer state: %w", subgoal, err)
		}
	}
	return nil
}

// streamOptimizerState and restoreStreamOptimizerState mirror
// pkg/ppo.RecurrentTrainer.OptimizerState/RestoreOptimizerState's own
// concatenate-policy-then-value logic exactly (duplicated here since
// those are methods on pkg/ppo's own private fields).
func streamOptimizerState(stream *recurrentStream) actorcritic.AdamState {
	policy := stream.policyAdam.State()
	value := stream.valueAdam.State()
	return actorcritic.AdamState{
		StepCount: policy.StepCount,
		Moment1:   append(append([][]float32{}, policy.Moment1...), value.Moment1...),
		Moment2:   append(append([][]float32{}, policy.Moment2...), value.Moment2...),
	}
}

func restoreStreamOptimizerState(stream *recurrentStream, state actorcritic.AdamState) error {
	policyCount := len(stream.network.Actor.PolicyParameters())
	if len(state.Moment1) < policyCount || len(state.Moment2) < policyCount {
		return fmt.Errorf("hierarchical: recurrent optimizer state has %d/%d tensors, need at least %d for the policy branch", len(state.Moment1), len(state.Moment2), policyCount)
	}
	policyState := actorcritic.AdamState{StepCount: state.StepCount, Moment1: state.Moment1[:policyCount], Moment2: state.Moment2[:policyCount]}
	valueState := actorcritic.AdamState{StepCount: state.StepCount, Moment1: state.Moment1[policyCount:], Moment2: state.Moment2[policyCount:]}
	if err := stream.policyAdam.RestoreState(policyState); err != nil {
		return fmt.Errorf("restoring policy optimizer state: %w", err)
	}
	if err := stream.valueAdam.RestoreState(valueState); err != nil {
		return fmt.Errorf("restoring value optimizer state: %w", err)
	}
	return nil
}
