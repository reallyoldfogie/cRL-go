package hierarchical

import (
	"bytes"
	"context"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// gridSlotLayout treats the hierarchical gridworld's observation as one
// slot block of two records covering its first features (the content
// doesn't need to be inventory-like to exercise the plumbing).
func gridSlotLayout(t *testing.T, gridSize int) actorcritic.InputLayout {
	t.Helper()
	env, err := hierarchicalGridWorldFactory(gridSize)(rand.New(rand.NewPCG(1, 1)))
	require.NoError(t, err)
	width := env.ObservationSize() / 2
	require.GreaterOrEqual(t, width, 2)
	return actorcritic.InputLayout{SlotBlocks: []actorcritic.SlotBlock{{
		Name: "test", Offset: 0, NumSlots: 2, SlotWidth: width, HiddenSize: 6, OutSize: 4,
		Groups: []actorcritic.SlotGroup{
			{Name: "bag", Start: 0, Count: 1, Pool: actorcritic.SlotPoolSumMax},
			{Name: "hand", Start: 1, Count: 1, Pool: actorcritic.SlotPoolConcat},
		},
	}}}
}

// TestRecurrentTrainerWithSlotEncodersTrainsAndRoundTrips: with
// Config.Layout set, the meta-controller and every sub-policy get their
// own encoders, training updates them, and they survive Save/Load.
func TestRecurrentTrainerWithSlotEncodersTrainsAndRoundTrips(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()
	cfg.Layout = gridSlotLayout(t, settings.GridSize)

	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)
	meta, subs := trainer.Params()
	require.True(t, meta.PolicyTrunk.Layout().Equal(cfg.Layout))
	before := append([]float32(nil), meta.PolicyTrunk.Encoders[0].W1.Data...)
	subBefore := append([]float32(nil), subs[0].ValueTrunk.Encoders[0].W2.Data...)

	for epoch := range settings.Epochs {
		_, err := trainer.RunEpoch(context.Background(), epoch)
		require.NoError(t, err)
	}
	meta, subs = trainer.Params()
	assert.NotEqual(t, before, meta.PolicyTrunk.Encoders[0].W1.Data, "training must update the meta-controller's encoder")
	assert.NotEqual(t, subBefore, subs[0].ValueTrunk.Encoders[0].W2.Data, "training must update a sub-policy's value encoder")

	var buf bytes.Buffer
	require.NoError(t, trainer.Save(&buf, testEnvironmentID, checkpoint.Metadata{}))
	loadedMeta, loadedSubs, _, err := RecurrentLoad(&buf, testEnvironmentID, cfg.NumSubgoals)
	require.NoError(t, err)
	assert.Equal(t, meta.PolicyTrunk.Encoders[0].W1.Data, loadedMeta.PolicyTrunk.Encoders[0].W1.Data)
	for i := range cfg.NumSubgoals {
		sub := loadedSubs[Subgoal(i)]
		require.True(t, sub.ValueTrunk.Layout().Equal(cfg.Layout), "sub-policy %d layout", i)
		assert.Equal(t, subs[Subgoal(i)].ValueTrunk.Encoders[0].B2.Data, sub.ValueTrunk.Encoders[0].B2.Data)
	}

	// Resuming from the loaded params is accepted with the same layout and
	// rejected without it.
	initial := &RecurrentInitialParams{Meta: loadedMeta, Subs: loadedSubs}
	_, err = NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), initial)
	require.NoError(t, err)
	noLayout := cfg
	noLayout.Layout = actorcritic.InputLayout{}
	_, err = NewRecurrent(settings, noLayout, hierarchicalGridWorldFactory(settings.GridSize), initial)
	assert.Error(t, err, "initial params with encoders must not be accepted under a config without them")
}
