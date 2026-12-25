package hierarchical

import (
	"fmt"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
)

// Config holds the hierarchy-specific knobs that don't fit
// config.Settings' shape (which assumes a single flat network). Knobs
// that already apply uniformly to any PPO-trained network — Gamma,
// GAELambda, ClipEpsilon, EntropyCoef, ValueCoef, PPOEpochs,
// MinibatchSize, RolloutSize, EpisodeLen, Workers, Seed — are reused
// directly from config.Settings by Trainer instead of being duplicated
// here.
type Config struct {
	// NumSubgoals is the width of the meta-controller's output layer:
	// how many coarse subgoals it chooses among. What each index means
	// is entirely up to the caller; see Subgoal's doc comment.
	NumSubgoals int
	// SubgoalInterval bounds how many environment steps a subgoal stays
	// active before the meta-controller decides again. For an
	// environment that doesn't implement rl.SubgoalTerminator it is a
	// fixed interval: a decision exactly every SubgoalInterval steps. For
	// one that does, the meta-controller also re-decides as soon as the
	// active subgoal reports termination, so SubgoalInterval becomes a
	// safety-valve cap on an activation that never terminates. It is also
	// every sub-policy's BPTT chunk length (see MetaChunkLen).
	SubgoalInterval int
	// MetaHiddenSize and SubHiddenSize are the meta-controller's and
	// every sub-policy's hidden layer width, respectively. Kept
	// separate (rather than one shared HiddenSize) since a
	// meta-controller reasoning over coarse subgoals and a sub-policy
	// choosing primitive actions are differently-sized problems.
	MetaHiddenSize int
	SubHiddenSize  int
	// MetaLearningRate and SubLearningRate are the meta-controller's
	// and every sub-policy's Adam learning rate, respectively, kept
	// separate for the same reason as the hidden sizes above —
	// mirroring mc-rl-go's HierarchicalConfig keeping MetaLR/SubLR
	// distinct.
	MetaLearningRate float32
	SubLearningRate  float32
	// MetaNumHiddenLayers and SubNumHiddenLayers are the meta-controller's
	// and every sub-policy's MLP hidden-layer depth, respectively, kept
	// separate for the same reason as the hidden sizes/learning rates
	// above. See
	// docs/plans/21-hierarchical-recurrence-and-configurable-depth.md,
	// Part A — this is actorcritic.NewParams' already-existing
	// numHiddenLayers knob, previously hardcoded to 2 at both of
	// trainer.go's call sites.
	MetaNumHiddenLayers int
	SubNumHiddenLayers  int
	// MetaChunkLen is the meta-controller's fixed BPTT chunk length, used
	// only by NewRecurrent (see
	// docs/plans/21-hierarchical-recurrence-and-configurable-depth.md,
	// Part B). Every sub-policy's chunk length is instead always
	// SubgoalInterval itself — one activation interval already is
	// exactly one chunk (see HierarchicalRecurrentRollout's own doc
	// comment) — so there is no separate SubChunkLen knob. Validate only
	// requires this to be non-negative (0 is a valid "unset" value for a
	// caller that only ever uses the non-recurrent New), mirroring
	// config.Settings.RecurrentChunkLen's own weak-in-Validate/
	// strict-in-constructor split with pkg/ppo.newRecurrentTrainer;
	// NewRecurrent itself requires this to be positive.
	MetaChunkLen int

	// Layout is the observation's slot-encoder layout (actorcritic
	// slot_encoder.go), applied to the meta-controller and every
	// sub-policy - each trunk gets its own learned encoder. The zero value
	// means no encoders (raw observation into the trunk, as before). A
	// sub-policy's subgoal one-hot is appended after the observation
	// (augmentObservation), so it lands among the plain features and the
	// block offsets hold for both. Initial params must carry the same
	// layout.
	Layout actorcritic.InputLayout
}

// newRecurrentNetwork creates fresh recurrent params with cfg.Layout's
// encoders (none for the zero layout).
func (cfg Config) newRecurrentNetwork(rng *rand.Rand, inputSize, hiddenSize, outputSize, numHiddenLayers int) (*actorcritic.RecurrentParams, error) {
	if len(cfg.Layout.SlotBlocks) == 0 {
		return actorcritic.NewRecurrentParams(rng, inputSize, hiddenSize, outputSize, numHiddenLayers), nil
	}
	return actorcritic.NewRecurrentParamsWithLayout(rng, cfg.Layout, inputSize, hiddenSize, outputSize, numHiddenLayers)
}

// newNetwork is newRecurrentNetwork's plain (non-recurrent) counterpart.
func (cfg Config) newNetwork(rng *rand.Rand, inputSize, hiddenSize, outputSize, numHiddenLayers int) (*actorcritic.Params, error) {
	if len(cfg.Layout.SlotBlocks) == 0 {
		return actorcritic.NewParams(rng, inputSize, hiddenSize, outputSize, numHiddenLayers), nil
	}
	return actorcritic.NewParamsWithLayout(rng, cfg.Layout, inputSize, hiddenSize, outputSize, numHiddenLayers)
}

// checkLayout rejects initial params whose encoder layout differs from
// cfg.Layout.
func (cfg Config) checkLayout(name string, got actorcritic.InputLayout) error {
	if !got.Equal(cfg.Layout) {
		return fmt.Errorf("hierarchical: %s initial params' slot-encoder layout does not match Config.Layout", name)
	}
	return nil
}

// Validate reports whether cfg describes a usable hierarchical
// configuration.
func (cfg Config) Validate() error {
	if cfg.NumSubgoals <= 0 {
		return fmt.Errorf("hierarchical: num_subgoals must be positive, got %d", cfg.NumSubgoals)
	}
	if cfg.SubgoalInterval <= 0 {
		return fmt.Errorf("hierarchical: subgoal_interval must be positive, got %d", cfg.SubgoalInterval)
	}
	if cfg.MetaHiddenSize <= 0 {
		return fmt.Errorf("hierarchical: meta_hidden_size must be positive, got %d", cfg.MetaHiddenSize)
	}
	if cfg.SubHiddenSize <= 0 {
		return fmt.Errorf("hierarchical: sub_hidden_size must be positive, got %d", cfg.SubHiddenSize)
	}
	if cfg.MetaLearningRate <= 0 {
		return fmt.Errorf("hierarchical: meta_learning_rate must be positive, got %g", cfg.MetaLearningRate)
	}
	if cfg.SubLearningRate <= 0 {
		return fmt.Errorf("hierarchical: sub_learning_rate must be positive, got %g", cfg.SubLearningRate)
	}
	if cfg.MetaNumHiddenLayers <= 0 {
		return fmt.Errorf("hierarchical: meta_num_hidden_layers must be positive, got %d", cfg.MetaNumHiddenLayers)
	}
	if cfg.SubNumHiddenLayers <= 0 {
		return fmt.Errorf("hierarchical: sub_num_hidden_layers must be positive, got %d", cfg.SubNumHiddenLayers)
	}
	if cfg.MetaChunkLen < 0 {
		return fmt.Errorf("hierarchical: meta_chunk_len must not be negative, got %d", cfg.MetaChunkLen)
	}
	return nil
}
