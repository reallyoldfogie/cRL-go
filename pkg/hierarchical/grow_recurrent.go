package hierarchical

import (
	"fmt"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
)

// GrowRecurrentSubgoals returns a new RecurrentInitialParams and Config
// usable directly with NewRecurrent(WithPersistentEnv(Pool)?), growing
// initial's subgoal count by addCount: the meta-controller's policy head
// gains addCount new output categories
// (actorcritic.GrowRecurrentPolicyHead), every existing sub-policy's
// input layer gains addCount new, always-zero-multiplied columns
// (actorcritic.GrowRecurrentInputSize — see its own doc comment for why
// this is exactly, not approximately, function-preserving for every
// existing subgoal), and addCount brand-new sub-policies are
// cold-started at cfg's own SubHiddenSize/SubNumHiddenLayers, one per
// newly-added index, immediately after initial's existing ones.
//
// obsSize and actionSpace are the environment's own
// ObservationSize()/ActionSpace() — the same values New/NewRecurrent
// would read from an envFactory-built environment, passed directly here
// instead so this stays a pure data transform with no environment
// dependency: a checkpoint can be grown entirely offline, without ever
// connecting to a real environment (see SaveRecurrentInitialParams(File)
// for why writing the result back out doesn't need one either), which
// matters for a tool meant to run against mc-agent's live checkpoints
// without standing up an mc-agent session just to do it.
//
// initial and cfg are both left unmodified. The returned Config copies
// every other field from cfg unchanged; only NumSubgoals differs. The
// caller still owns deciding what each newly-added index actually means
// (see Subgoal's own doc comment) and wiring the environment to behave
// accordingly — this function only ever touches network shapes, never
// environment behavior.
//
// addCount must be positive. initial must already be a valid bundle for
// cfg (checked the same way NewRecurrent itself would via
// validateRecurrentInitialParams) and every one of its networks' own
// input/output sizes must match obsSize/actionSpace, checked explicitly
// here (rather than deferred to whatever eventually calls NewRecurrent
// on the result) specifically because a caller that only ever grows and
// saves, never constructing a live trainer, would otherwise have no way
// to catch a mismatch until a much later training run fails to load it.
func GrowRecurrentSubgoals(initial *RecurrentInitialParams, cfg Config, addCount, obsSize, actionSpace int, rng *rand.Rand) (*RecurrentInitialParams, Config, error) {
	if addCount <= 0 {
		return nil, Config{}, fmt.Errorf("hierarchical: GrowRecurrentSubgoals: addCount must be positive, got %d", addCount)
	}
	if err := validateRecurrentInitialParams(initial, cfg); err != nil {
		return nil, Config{}, fmt.Errorf("hierarchical: GrowRecurrentSubgoals: initial: %w", err)
	}
	if err := validateRecurrentNetworkShape("meta-controller", initial.Meta, obsSize, cfg.MetaHiddenSize, cfg.NumSubgoals); err != nil {
		return nil, Config{}, fmt.Errorf("hierarchical: GrowRecurrentSubgoals: %w", err)
	}
	oldCount := cfg.NumSubgoals
	for i := range oldCount {
		subgoal := Subgoal(i)
		if err := validateRecurrentNetworkShape(fmt.Sprintf("sub-policy %d", i), initial.Subs[subgoal], obsSize+oldCount, cfg.SubHiddenSize, actionSpace); err != nil {
			return nil, Config{}, fmt.Errorf("hierarchical: GrowRecurrentSubgoals: %w", err)
		}
	}

	newCfg := cfg
	newCfg.NumSubgoals = oldCount + addCount

	grownMeta, err := actorcritic.GrowRecurrentPolicyHead(initial.Meta, addCount, rng)
	if err != nil {
		return nil, Config{}, fmt.Errorf("hierarchical: GrowRecurrentSubgoals: meta-controller: %w", err)
	}

	subs := make(map[Subgoal]*actorcritic.RecurrentParams, newCfg.NumSubgoals)
	for i := range oldCount {
		subgoal := Subgoal(i)
		grown, err := actorcritic.GrowRecurrentInputSize(initial.Subs[subgoal], addCount)
		if err != nil {
			return nil, Config{}, fmt.Errorf("hierarchical: GrowRecurrentSubgoals: sub-policy %d: %w", i, err)
		}
		subs[subgoal] = grown
	}
	for i := oldCount; i < newCfg.NumSubgoals; i++ {
		params, err := newCfg.newRecurrentNetwork(rng, obsSize+newCfg.NumSubgoals, cfg.SubHiddenSize, actionSpace, cfg.SubNumHiddenLayers)
		if err != nil {
			return nil, Config{}, fmt.Errorf("hierarchical: GrowRecurrentSubgoals: new sub-policy %d: %w", i, err)
		}
		subs[Subgoal(i)] = params
	}

	return &RecurrentInitialParams{Meta: grownMeta, Subs: subs}, newCfg, nil
}
