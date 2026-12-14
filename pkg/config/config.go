// Package config holds training hyperparameters (Settings), a JSON
// config-file loader, and CLI-flag overlay logic: CLI flags override
// config-file values when both are present.
//
// Config *code* lives here; the actual default config *data* lives in
// configs/config.json at the module root.
package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
)

// Settings holds every tunable hyperparameter for a training run. Field
// names use JSON tags matching configs/config.json.
type Settings struct {
	// Epochs is the number of training epochs to run.
	Epochs int `json:"epochs"`
	// RolloutSize is the number of trajectories collected per epoch.
	RolloutSize int `json:"rollout_size"`
	// EpisodeLen is the maximum number of steps per trajectory.
	EpisodeLen int `json:"episode_len"`
	// Gamma is the discount factor applied to future rewards when
	// computing reward-to-go.
	Gamma float32 `json:"gamma"`
	// LearningRate scales the averaged gradient in each SGD step.
	LearningRate float32 `json:"learning_rate"`
	// GridSize is the number of cells in the environment's grid; must be
	// a perfect square (e.g. 36 for a 6x6 grid).
	GridSize int `json:"grid_size"`
	// HiddenSize is the width of both hidden layers in the policy MLP.
	HiddenSize int `json:"hidden_size"`
	// Seed is the master RNG seed. Per-worker seeds for concurrent
	// rollout collection are derived from this value so that a fixed
	// seed reproduces the same set of worker streams regardless of
	// goroutine scheduling order.
	Seed uint64 `json:"seed"`
	// Workers is the number of goroutines used for concurrent rollout
	// collection.
	Workers int `json:"workers"`

	// ClipEpsilon bounds how far pkg/ppo's probability ratio is allowed
	// to move (to [1-ClipEpsilon, 1+ClipEpsilon]) before the clipped
	// surrogate objective stops rewarding further movement in that
	// direction.
	ClipEpsilon float32 `json:"clip_eps"`
	// EntropyCoef scales the entropy bonus subtracted from pkg/ppo's and
	// pkg/reinforce's loss, encouraging continued exploration.
	EntropyCoef float32 `json:"entropy_coef"`
	// ValueCoef scales the value-function squared-error loss relative to
	// the clipped-surrogate policy loss in pkg/ppo's combined objective.
	ValueCoef float32 `json:"value_coef"`
	// GAELambda is the lambda parameter of Generalized Advantage
	// Estimation (see pkg/ppo's computeGAE): 0 recovers a one-step TD
	// advantage, 1 recovers the plain discounted reward-to-go.
	GAELambda float32 `json:"gae_lambda"`
	// PPOEpochs is the number of shuffled-minibatch passes pkg/ppo's
	// trainer makes over each collected batch of rollouts before
	// discarding it and collecting a new one.
	PPOEpochs int `json:"ppo_epochs"`
	// MinibatchSize is the number of individual (observation, action,
	// ...) steps pkg/ppo's trainer includes in each Adam update.
	MinibatchSize int `json:"minibatch_size"`
	// MaxGradNorm is the max L2 norm (across every parameter together)
	// pkg/ppo's trainer rescales each minibatch's averaged gradient down
	// to before applying it via actorcritic.NewAdamWithGradClip; 0
	// disables clipping. See that function's own doc comment for why
	// this matters: neither the clipped-surrogate ratio nor advantage
	// normalization bounds the raw gradient magnitude a rare
	// high-variance minibatch can produce, and Adam's own per-parameter
	// adaptive scaling only catches up to it gradually.
	MaxGradNorm float32 `json:"max_grad_norm"`

	// RecurrentChunkLen is the fixed number of consecutive steps of one
	// rollout pkg/ppo's RecurrentTrainer trains on in a single
	// Forward/Backward call (backprop through time over that many
	// unrolled timesteps) — 0 disables recurrence entirely and is
	// unused by the plain (non-recurrent) Trainer. See
	// docs/plans/20-configurable-depth-step-memory-and-dynamic-architecture.md,
	// Part B, for why recurrence forces training on fixed-length
	// contiguous chunks rather than individually-shuffled steps the way
	// the non-recurrent Trainer does. MinibatchSize/PPOEpochs count
	// chunks, not individual steps, once this is set.
	RecurrentChunkLen int `json:"recurrent_chunk_len"`

	// UpdateReservedCPUs is how many of runtime.NumCPU()'s cores
	// RecurrentTrainer's parallel update phase (see
	// pkg/ppo.updateWorkerCount) deliberately leaves unclaimed, so it
	// doesn't compete for every core with whatever else shares the host
	// (found live, 2026-11-23, mc-rsi-trainer: a live Minecraft server,
	// Grafana, Prometheus and Docker all sharing one 6-core box with the
	// trainer - load average roughly double the core count, sustained
	// iowait and swap once the update phase started claiming every
	// core). This package has no way to detect what else is running on
	// its host, so this is an operator-set reservation, not a heuristic.
	// Enforced minimum of 1 (see Validate) - 0 would silently undo the
	// whole point of this field. Defaults to 2.
	UpdateReservedCPUs int `json:"update_reserved_cpus"`

	// DisableBLAS turns off pkg/mat's gonum-backed BLAS matmul (see
	// pkg/mat.SetBLASBackend), falling back to this package's own
	// original hand-written loops, process-wide. Named so its zero
	// value (false) is the recommended default - BLAS enabled - even
	// for a Settings built as a struct literal rather than via Default
	// (as most of this package's own tests do): a field that defaulted
	// to "on" would need every such literal updated to opt in, which is
	// exactly backwards from "BLAS being the default" (2026-11-23).
	// Wired up once per trainer construction - see
	// pkg/ppo.newTrainer/newRecurrentTrainer - not validated here since
	// every bool value is meaningful.
	DisableBLAS bool `json:"disable_blas"`
}

// Default returns the out-of-the-box hyperparameters, matching the
// original C implementation's hardcoded constants (env.c/model.c) except
// where noted in docs/05-porting-notes.md and for LearningRate (see its
// own note immediately below).
func Default() Settings {
	return Settings{
		Epochs:      2000,
		RolloutSize: 64,
		EpisodeLen:  100,
		Gamma:       0.99,
		// LearningRate: lowered from the original C implementation's
		// 0.05 to 0.001, 2026-12-14. 0.05 was tuned for that small
		// toy grid-world and is wildly too high for a non-trivial
		// policy network: a caller that builds a Settings for a real
		// task (mc-rsi-trainer's 128-wide, 27-action Minecraft
		// policy, say) without overriding LearningRate inherits this
		// value by default, and found live, 2026-12-14, that it
		// reliably detonates the very first PPO update (cold value
		// function -> huge GAE advantages -> one oversized Adam step)
		// into permanent softmax/ReLU saturation: policy entropy and
		// policy gradient norm pinned at exactly 0 from epoch ~2
		// onward, for the rest of the run, with no recovery - the
		// value network keeps training normally throughout, since
		// only the policy head's own output saturates. 0.001 is the
		// value mc-rsi-trainer's own production run already found
		// necessary and has used safely for weeks (its own
		// trainer-config-recurrent.json) - this just makes that the
		// shared default instead of something every caller has to
		// remember to override by hand.
		LearningRate:       0.001,
		GridSize:           36,
		HiddenSize:         128,
		Seed:               42,
		Workers:            runtime.NumCPU(),
		ClipEpsilon:        0.2,
		EntropyCoef:        0.01,
		ValueCoef:          0.5,
		GAELambda:          0.95,
		PPOEpochs:          4,
		MinibatchSize:      64,
		MaxGradNorm:        0.5,
		UpdateReservedCPUs: 2,
	}
}

// Load reads Settings from a JSON file at path, starting from Default()
// and overwriting only the fields present in the file. If path does not
// exist, Load returns Default() unchanged (a config file is optional).
func Load(path string) (Settings, error) {
	settings := Default()

	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return settings, nil
	}
	if err != nil {
		return Settings{}, fmt.Errorf("config: reading %s: %w", path, err)
	}

	if err := json.Unmarshal(data, &settings); err != nil {
		return Settings{}, fmt.Errorf("config: parsing %s: %w", path, err)
	}
	return settings, nil
}

// Validate reports whether s describes a usable training configuration.
func (s Settings) Validate() error {
	side := int(math.Sqrt(float64(s.GridSize)))
	if side*side != s.GridSize {
		return fmt.Errorf("config: grid_size %d must be a perfect square", s.GridSize)
	}
	if s.RolloutSize <= 0 {
		return fmt.Errorf("config: rollout_size must be positive, got %d", s.RolloutSize)
	}
	if s.EpisodeLen <= 0 {
		return fmt.Errorf("config: episode_len must be positive, got %d", s.EpisodeLen)
	}
	if s.HiddenSize <= 0 {
		return fmt.Errorf("config: hidden_size must be positive, got %d", s.HiddenSize)
	}
	if s.Workers <= 0 {
		return fmt.Errorf("config: workers must be positive, got %d", s.Workers)
	}
	if s.ClipEpsilon <= 0 {
		return fmt.Errorf("config: clip_eps must be positive, got %g", s.ClipEpsilon)
	}
	if s.EntropyCoef < 0 {
		return fmt.Errorf("config: entropy_coef must not be negative, got %g", s.EntropyCoef)
	}
	if s.ValueCoef < 0 {
		return fmt.Errorf("config: value_coef must not be negative, got %g", s.ValueCoef)
	}
	if s.GAELambda < 0 || s.GAELambda > 1 {
		return fmt.Errorf("config: gae_lambda must be in [0, 1], got %g", s.GAELambda)
	}
	if s.PPOEpochs <= 0 {
		return fmt.Errorf("config: ppo_epochs must be positive, got %d", s.PPOEpochs)
	}
	if s.MinibatchSize <= 0 {
		return fmt.Errorf("config: minibatch_size must be positive, got %d", s.MinibatchSize)
	}
	if s.MaxGradNorm < 0 {
		return fmt.Errorf("config: max_grad_norm must not be negative, got %g", s.MaxGradNorm)
	}
	if s.RecurrentChunkLen < 0 {
		return fmt.Errorf("config: recurrent_chunk_len must not be negative, got %d", s.RecurrentChunkLen)
	}
	if s.UpdateReservedCPUs < 1 {
		return fmt.Errorf("config: update_reserved_cpus must be at least 1, got %d", s.UpdateReservedCPUs)
	}
	return nil
}
