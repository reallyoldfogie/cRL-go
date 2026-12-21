package hierarchical

import (
	"context"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// smallRecurrentTestConfig mirrors smallTestConfig, adding the
// recurrent-only MetaChunkLen knob NewRecurrent requires.
func smallRecurrentTestConfig() Config {
	cfg := smallTestConfig()
	cfg.MetaChunkLen = 2
	return cfg
}

func TestRecurrentRunEpochSmokeTestNoPanicsOrNaNs(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()

	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)

	for epoch := range settings.Epochs {
		stats, err := trainer.RunEpoch(context.Background(), epoch)
		require.NoError(t, err)

		assert.False(t, math.IsNaN(float64(stats.AverageReturn)), "epoch %d: average return is NaN", epoch)
		assert.GreaterOrEqual(t, stats.SampleCount, 0)
		assert.Equal(t, epoch, stats.Epoch)
	}
}

func TestRecurrentRunEpochIsDeterministicForAFixedSeed(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()

	trainerA, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)
	statsA, err := trainerA.RunEpoch(context.Background(), 0)
	require.NoError(t, err)

	trainerB, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)
	statsB, err := trainerB.RunEpoch(context.Background(), 0)
	require.NoError(t, err)

	assert.Equal(t, statsA, statsB)
}

func TestNewRecurrentRejectsInvalidSettings(t *testing.T) {
	settings := smallTestSettings()
	settings.GridSize = 10 // not a perfect square
	cfg := smallRecurrentTestConfig()

	_, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	assert.Error(t, err)
}

func TestNewRecurrentRejectsInvalidConfig(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()
	cfg.NumSubgoals = 0

	_, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	assert.Error(t, err)
}

// TestNewRecurrentRejectsZeroMetaChunkLen confirms NewRecurrent, unlike
// Config.Validate (which only requires MetaChunkLen >= 0 — see its own
// doc comment), rejects a zero MetaChunkLen outright: a RecurrentTrainer
// genuinely needs a positive chunk length to build its
// ppo.RecurrentTrainingNetworks, mirroring pkg/ppo.newRecurrentTrainer's
// own strict check of settings.RecurrentChunkLen.
func TestNewRecurrentRejectsZeroMetaChunkLen(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()
	cfg.MetaChunkLen = 0

	_, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	assert.Error(t, err)
}
