package hierarchical

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// subgoalAwareTestEnv implements rl.SubgoalAware, recording every call so
// a test can confirm notifyActiveSubgoal fires at the right points -
// episode start, and every later Config.SubgoalInterval boundary
// (docs/plans/37-hierarchical-rl-task-autonomy.md, local to
// mc-rsi-trainer, untracked).
type subgoalAwareTestEnv struct {
	steps    int
	notified []int
}

func (e *subgoalAwareTestEnv) Reset(ctx context.Context) (rl.Observation, error) {
	e.steps = 0
	return rl.Observation{Values: []float32{0, 0}}, nil
}

func (e *subgoalAwareTestEnv) Step(ctx context.Context, action rl.Action) (rl.StepResult, error) {
	e.steps++
	return rl.StepResult{
		Observation: rl.Observation{Values: []float32{0, 0}},
		Reward:      1,
		Done:        e.steps >= 6,
	}, nil
}

func (*subgoalAwareTestEnv) ObservationSize() int { return 2 }
func (*subgoalAwareTestEnv) ActionSpace() int     { return 3 }

func (e *subgoalAwareTestEnv) SetActiveSubgoal(subgoal int) error {
	e.notified = append(e.notified, subgoal)
	return nil
}

// TestNotifyActiveSubgoalCalledOnEverySelection confirms
// collectHierarchicalTrajectoryFromEnv calls rl.SubgoalAware.SetActiveSubgoal
// once at episode start and again at every SubgoalInterval boundary - 3
// selections total over a 6-step episode with SubgoalInterval=2 - not
// once per primitive step.
func TestNotifyActiveSubgoalCalledOnEverySelection(t *testing.T) {
	settings := smallTestSettings()
	settings.RolloutSize = 1
	settings.Workers = 1
	settings.EpisodeLen = 6
	cfg := smallTestConfig()
	cfg.SubgoalInterval = 2

	env := &subgoalAwareTestEnv{}
	factory := func(rng *rand.Rand) (rl.Environment, error) {
		return env, nil
	}

	trainer, err := New(settings, cfg, reinforce.EnvFactory(factory), nil)
	require.NoError(t, err)

	_, err = trainer.RunEpoch(context.Background(), 0)
	require.NoError(t, err)

	require.Len(t, env.notified, 3, "want exactly 3 selections (episode start + 2 reselections) over a 6-step episode with SubgoalInterval=2")
	for _, subgoal := range env.notified {
		assert.GreaterOrEqual(t, subgoal, 0)
		assert.Less(t, subgoal, cfg.NumSubgoals)
	}
}

// TestRecurrentNotifyActiveSubgoalCalledOnEverySelection mirrors
// TestNotifyActiveSubgoalCalledOnEverySelection for RecurrentTrainer
// (recurrent_rollout.go's own two selection sites).
func TestRecurrentNotifyActiveSubgoalCalledOnEverySelection(t *testing.T) {
	settings := smallTestSettings()
	settings.RolloutSize = 1
	settings.Workers = 1
	settings.EpisodeLen = 6
	cfg := smallRecurrentTestConfig()
	cfg.SubgoalInterval = 2

	env := &subgoalAwareTestEnv{}
	factory := func(rng *rand.Rand) (rl.Environment, error) {
		return env, nil
	}

	trainer, err := NewRecurrent(settings, cfg, reinforce.EnvFactory(factory), nil)
	require.NoError(t, err)

	_, err = trainer.RunEpoch(context.Background(), 0)
	require.NoError(t, err)

	require.Len(t, env.notified, 3, "want exactly 3 selections (episode start + 2 reselections) over a 6-step episode with SubgoalInterval=2")
	for _, subgoal := range env.notified {
		assert.GreaterOrEqual(t, subgoal, 0)
		assert.Less(t, subgoal, cfg.NumSubgoals)
	}
}
