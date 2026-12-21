package hierarchical

import (
	"bytes"
	"path/filepath"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRecurrentTrainerSaveLoadRoundTripPreservesWeights(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()

	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)

	var buf bytes.Buffer
	require.NoError(t, trainer.Save(&buf, testEnvironmentID, checkpoint.Metadata{}))

	meta, subs, _, err := RecurrentLoad(&buf, testEnvironmentID, cfg.NumSubgoals)
	require.NoError(t, err)

	wantMeta, wantSubs := trainer.Params()
	assert.Equal(t, wantMeta.PolicyTrunk.Hidden[0].W.Data, meta.PolicyTrunk.Hidden[0].W.Data)
	assert.Equal(t, wantMeta.PolicyTrunk.Wpi.Data, meta.PolicyTrunk.Wpi.Data)
	assert.Equal(t, wantMeta.ValueTrunk.Wv.Data, meta.ValueTrunk.Wv.Data)
	assert.Equal(t, wantMeta.PolicyLSTM.WxF.Data, meta.PolicyLSTM.WxF.Data)
	assert.Equal(t, wantMeta.ValueLSTM.WhG.Data, meta.ValueLSTM.WhG.Data)

	require.Len(t, subs, cfg.NumSubgoals)
	for i := range cfg.NumSubgoals {
		subgoal := Subgoal(i)
		assert.Equal(t, wantSubs[subgoal].PolicyTrunk.Hidden[0].W.Data, subs[subgoal].PolicyTrunk.Hidden[0].W.Data)
		assert.Equal(t, wantSubs[subgoal].PolicyTrunk.Wpi.Data, subs[subgoal].PolicyTrunk.Wpi.Data)
		assert.Equal(t, wantSubs[subgoal].ValueTrunk.Wv.Data, subs[subgoal].ValueTrunk.Wv.Data)
		assert.Equal(t, wantSubs[subgoal].PolicyLSTM.BF.Data, subs[subgoal].PolicyLSTM.BF.Data)
	}
}

func TestRecurrentTrainerSaveLoadRoundTripPreservesMetadata(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()

	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)

	metadata := checkpoint.Metadata{Epoch: 12, BestReturn: 3.5, TotalUpdates: 480}

	var buf bytes.Buffer
	require.NoError(t, trainer.Save(&buf, testEnvironmentID, metadata))

	_, _, loadedMetadata, err := RecurrentLoad(&buf, testEnvironmentID, cfg.NumSubgoals)
	require.NoError(t, err)
	assert.Equal(t, metadata, loadedMetadata)
}

func TestRecurrentTrainerSaveFileLoadFileRoundTrip(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()

	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)

	path := filepath.Join(t.TempDir(), "recurrent-checkpoint.json")
	require.NoError(t, trainer.SaveFile(path, testEnvironmentID, checkpoint.Metadata{Epoch: 9}))

	meta, subs, metadata, err := RecurrentLoadFile(path, testEnvironmentID, cfg.NumSubgoals)
	require.NoError(t, err)
	assert.NotNil(t, meta)
	assert.Len(t, subs, cfg.NumSubgoals)
	assert.Equal(t, 9, metadata.Epoch)
}

func TestRecurrentLoadFileRejectsMissingFile(t *testing.T) {
	_, _, _, err := RecurrentLoadFile(filepath.Join(t.TempDir(), "does-not-exist.json"), testEnvironmentID, 3)
	assert.Error(t, err)
}

// TestRecurrentLoadRejectsMismatchedEnvironmentID confirms RecurrentLoad
// validates EnvironmentID like Load does, so a checkpoint trained for
// one environment is never silently resumed against a different one.
func TestRecurrentLoadRejectsMismatchedEnvironmentID(t *testing.T) {
	settings := smallTestSettings()
	cfg := smallRecurrentTestConfig()

	trainer, err := NewRecurrent(settings, cfg, hierarchicalGridWorldFactory(settings.GridSize), nil)
	require.NoError(t, err)

	var buf bytes.Buffer
	require.NoError(t, trainer.Save(&buf, testEnvironmentID, checkpoint.Metadata{}))

	_, _, _, err = RecurrentLoad(&buf, "a-different-environment", cfg.NumSubgoals)
	assert.Error(t, err)
}
