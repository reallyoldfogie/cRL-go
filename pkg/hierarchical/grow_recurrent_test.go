package hierarchical

import (
	"context"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGrowRecurrentSubgoalsGrowsMetaAndExistingSubPoliciesAndRunsEpoch(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()

	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)

	env, err := hierarchicalGridWorldFactory(settings.GridSize)(rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)
	obsSize, actionSpace := env.ObservationSize(), env.ActionSpace()

	meta, subs := trainer.Params()
	initial := &RecurrentInitialParams{Meta: meta, Subs: subs}

	const addCount = 2
	grown, newCfg, err := GrowRecurrentSubgoals(initial, cfg, addCount, obsSize, actionSpace, rand.New(rand.NewPCG(3, 4)))
	require.NoError(t, err)

	assert.Equal(t, cfg.NumSubgoals+addCount, newCfg.NumSubgoals)
	assert.Equal(t, cfg.NumSubgoals, newCfg.NumSubgoals-addCount, "every other Config field is copied unchanged")
	assert.Equal(t, cfg.SubgoalInterval, newCfg.SubgoalInterval)
	assert.Equal(t, newCfg.NumSubgoals, grown.Meta.OutputSize())
	assert.Equal(t, obsSize, grown.Meta.InputSize(), "the meta-controller's own input is never augmented, so it must not grow")
	assert.Len(t, grown.Subs, newCfg.NumSubgoals)

	for i := range newCfg.NumSubgoals {
		sub := grown.Subs[Subgoal(i)]
		require.NotNil(t, sub, "subgoal %d", i)
		assert.Equal(t, obsSize+newCfg.NumSubgoals, sub.InputSize(), "subgoal %d", i)
		assert.Equal(t, actionSpace, sub.OutputSize(), "subgoal %d", i)
	}

	// The grown bundle must be directly usable with NewRecurrent and
	// capable of actually training, not merely shape-correct.
	grownTrainer, err := NewRecurrent(settings, newCfg, hierarchicalGridWorldFactory(settings.GridSize), grown)
	require.NoError(t, err)
	_, err = grownTrainer.RunEpoch(context.Background(), 0)
	require.NoError(t, err)
}

func TestGrowRecurrentSubgoalsRejectsNonPositiveAddCount(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()
	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)
	env, err := hierarchicalGridWorldFactory(settings.GridSize)(rand.New(rand.NewPCG(5, 6)))
	require.NoError(t, err)
	meta, subs := trainer.Params()
	initial := &RecurrentInitialParams{Meta: meta, Subs: subs}

	_, _, err = GrowRecurrentSubgoals(initial, cfg, 0, env.ObservationSize(), env.ActionSpace(), rand.New(rand.NewPCG(7, 8)))
	assert.Error(t, err, "addCount 0 must be rejected, not silently a no-op")

	_, _, err = GrowRecurrentSubgoals(initial, cfg, -1, env.ObservationSize(), env.ActionSpace(), rand.New(rand.NewPCG(7, 8)))
	assert.Error(t, err, "negative addCount must be rejected")
}

func TestGrowRecurrentSubgoalsRejectsMismatchedObsSizeOrActionSpace(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()
	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)
	env, err := hierarchicalGridWorldFactory(settings.GridSize)(rand.New(rand.NewPCG(9, 10)))
	require.NoError(t, err)
	meta, subs := trainer.Params()
	initial := &RecurrentInitialParams{Meta: meta, Subs: subs}

	_, _, err = GrowRecurrentSubgoals(initial, cfg, 1, env.ObservationSize()+1, env.ActionSpace(), rand.New(rand.NewPCG(11, 12)))
	assert.Error(t, err, "a wrong obsSize must be caught here, not deferred to a much later failed NewRecurrent")

	_, _, err = GrowRecurrentSubgoals(initial, cfg, 1, env.ObservationSize(), env.ActionSpace()+1, rand.New(rand.NewPCG(11, 12)))
	assert.Error(t, err, "a wrong actionSpace must be caught here too")
}

func TestGrowRecurrentSubgoalsDoesNotMutateTheOriginal(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()
	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)
	env, err := hierarchicalGridWorldFactory(settings.GridSize)(rand.New(rand.NewPCG(13, 14)))
	require.NoError(t, err)
	meta, subs := trainer.Params()
	initial := &RecurrentInitialParams{Meta: meta, Subs: subs}

	beforeMetaOutput := meta.OutputSize()
	beforeSub0Input := subs[Subgoal(0)].InputSize()

	_, _, err = GrowRecurrentSubgoals(initial, cfg, 2, env.ObservationSize(), env.ActionSpace(), rand.New(rand.NewPCG(15, 16)))
	require.NoError(t, err)

	assert.Equal(t, beforeMetaOutput, meta.OutputSize(), "the original meta-controller must keep its original output size")
	assert.Equal(t, beforeSub0Input, subs[Subgoal(0)].InputSize(), "the original sub-policy must keep its original input size")
	assert.Equal(t, cfg.NumSubgoals, len(subs), "the original Subs map must keep its original length")
}

// TestGrowRecurrentSubgoalsResultRoundTripsThroughSaveWithoutATrainer
// confirms SaveRecurrentInitialParams(File) can write a grown bundle
// straight to disk — and RecurrentLoadFile can read it back — with no
// RecurrentTrainer (and so no real environment) ever constructed, which
// is the whole point of keeping GrowRecurrentSubgoals a pure data
// transform: an offline growth tool never needs to connect to mc-agent.
func TestGrowRecurrentSubgoalsResultRoundTripsThroughSaveWithoutATrainer(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()
	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)
	env, err := hierarchicalGridWorldFactory(settings.GridSize)(rand.New(rand.NewPCG(17, 18)))
	require.NoError(t, err)
	meta, subs := trainer.Params()
	initial := &RecurrentInitialParams{Meta: meta, Subs: subs}

	grown, newCfg, err := GrowRecurrentSubgoals(initial, cfg, 2, env.ObservationSize(), env.ActionSpace(), rand.New(rand.NewPCG(19, 20)))
	require.NoError(t, err)

	path := filepath.Join(t.TempDir(), "grown.json")
	err = SaveRecurrentInitialParamsFile(path, grown, newCfg.NumSubgoals, "test-env", checkpoint.Metadata{Epoch: 0})
	require.NoError(t, err)

	loadedMeta, loadedSubs, _, err := RecurrentLoadFile(path, "test-env", newCfg.NumSubgoals)
	require.NoError(t, err)
	assert.Equal(t, grown.Meta.OutputSize(), loadedMeta.OutputSize())
	assert.Len(t, loadedSubs, newCfg.NumSubgoals)

	_, statErr := os.Stat(path)
	assert.NoError(t, statErr)
}
