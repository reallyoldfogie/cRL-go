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

// taskRewardEnv pays a step reward of 10 (a subgoal bonus) but reports
// only 1 of it as the episode task's share (rl.TaskRewarder). It
// terminates the active subgoal after steps 2 and 3, like
// terminatingEnv, so the meta stream gets several intervals.
type taskRewardEnv struct{ terminatingEnv }

func (e *taskRewardEnv) Step(ctx context.Context, action rl.Action) (rl.StepResult, error) {
	result, err := e.terminatingEnv.Step(ctx, action)
	result.Reward = 10
	return result, err
}

func (*taskRewardEnv) TaskReward() float32 { return 1 }

func newTaskRewardEnvFactory() reinforce.EnvFactory {
	return reinforce.EnvFactory(func(*rand.Rand) (rl.Environment, error) {
		return &taskRewardEnv{terminatingEnv{terminateAt: map[int]bool{2: true, 3: true}}}, nil
	})
}

// checkTaskRewardSplit: each meta transition's reward is its interval's
// length (1 per step, the task share), while every sub-policy transition
// keeps the full step reward of 10.
func checkTaskRewardSplit(t *testing.T, meta []rl.Transition, subs [][]rl.Transition, episodeLen int) {
	t.Helper()
	lengths := metaIntervalLengths(t, meta, episodeLen)
	require.Len(t, meta, len(lengths))
	for i, tr := range meta {
		assert.Equal(t, float32(lengths[i]), tr.Reward, "meta interval %d reward", i)
	}
	steps := 0
	for _, segment := range subs {
		for _, tr := range segment {
			assert.Equal(t, float32(10), tr.Reward)
			steps++
		}
	}
	assert.Equal(t, episodeLen, steps)
}

func TestCollectHierarchicalTrajectoryPaysTheMetaControllerTheTaskReward(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	cfg := terminationTestConfig()
	metaParams, subParams := testHierarchicalParams(rng, cfg, 2, 2)
	rollout, err := collectHierarchicalTrajectory(context.Background(), metaParams, subParams, cfg, newTaskRewardEnvFactory(), 9, rng)
	require.NoError(t, err)
	var subs [][]rl.Transition
	for _, segments := range rollout.SubRollouts {
		for _, segment := range segments {
			subs = append(subs, segment.Episode.Transitions)
		}
	}
	checkTaskRewardSplit(t, rollout.MetaRollout.Episode.Transitions, subs, 9)
}

func TestCollectHierarchicalRecurrentTrajectoryPaysTheMetaControllerTheTaskReward(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	cfg := terminationTestConfig()
	metaParams, subParams := testHierarchicalRecurrentParams(rng, cfg, 2, 2)
	rollout, err := collectHierarchicalRecurrentTrajectory(context.Background(), metaParams, subParams, cfg, newTaskRewardEnvFactory(), 9, rng)
	require.NoError(t, err)
	var subs [][]rl.Transition
	for _, segments := range rollout.SubRollouts {
		for _, segment := range segments {
			subs = append(subs, segment.Episode.Transitions)
		}
	}
	checkTaskRewardSplit(t, rollout.MetaRollout.Episode.Transitions, subs, 9)
}

// Without rl.TaskRewarder the meta-controller still gets the full step
// reward, as before.
func TestTaskRewardOfFallsBackToTheStepReward(t *testing.T) {
	result := rl.StepResult{Reward: 7}
	assert.Equal(t, float32(7), rl.TaskRewardOf(&terminatingEnv{}, result))
	assert.Equal(t, float32(1), rl.TaskRewardOf(&taskRewardEnv{}, result))
}
