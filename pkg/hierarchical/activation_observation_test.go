package hierarchical

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/require"
)

// activationObserverEnv implements rl.SubgoalAware and
// rl.SubgoalActivationObserver. Step observations are {step, 0}; each
// activation's observation is {100 + activation number, 1}, so a test can
// tell which observation each recorded transition was built from. With
// report false it never reports an activation observation (a
// continuation-only environment).
type activationObserverEnv struct {
	step        int
	activations int
	report      bool
}

func (e *activationObserverEnv) Reset(ctx context.Context) (rl.Observation, error) {
	e.step, e.activations = 0, 0
	return rl.Observation{Values: []float32{0, 0}}, nil
}

func (e *activationObserverEnv) Step(ctx context.Context, action rl.Action) (rl.StepResult, error) {
	e.step++
	return rl.StepResult{Observation: rl.Observation{Values: []float32{float32(e.step), 0}}, Reward: 1}, nil
}

func (*activationObserverEnv) ObservationSize() int { return 2 }
func (*activationObserverEnv) ActionSpace() int     { return 2 }

func (e *activationObserverEnv) SetActiveSubgoal(int) error {
	e.activations++
	return nil
}

func (e *activationObserverEnv) SubgoalActivationObservation() (rl.Observation, bool) {
	if !e.report {
		return rl.Observation{}, false
	}
	return rl.Observation{Values: []float32{float32(100 + e.activations), 1}}, true
}

// checkActivationObservations asserts, over a 7-step episode with
// SubgoalInterval 3 (activations at steps 0, 3 and 6), that each
// sub-policy segment's first input is the activation observation when the
// env reports one (and the preceding Step/Reset observation otherwise),
// that later steps in a segment use Step observations, and that every
// meta transition records the pre-switch observation.
func checkActivationObservations(t *testing.T, report bool, metaObs []rl.Observation, segments [][]rl.Transition) {
	t.Helper()
	require.Len(t, metaObs, 3)
	for i, want := range []float32{0, 3, 6} {
		require.Equal(t, []float32{want, 0}, metaObs[i].Values, "meta transition %d must record the pre-switch observation", i)
	}

	firsts := map[float32]bool{}
	for _, seg := range segments {
		require.NotEmpty(t, seg)
		first := seg[0].Observation.Values[:2]
		if report {
			require.Equal(t, float32(1), first[1], "a segment's first sub-policy input must be the activation observation, got %v", first)
		} else {
			require.Equal(t, float32(0), first[1], "with no activation observation reported, the Step/Reset observation is used, got %v", first)
		}
		firsts[first[0]] = true
		for j, tr := range seg[1:] {
			require.Equal(t, float32(0), tr.Observation.Values[1], "segment step %d must use a Step observation", j+1)
		}
	}
	want := map[float32]bool{0: true, 3: true, 6: true}
	if report {
		want = map[float32]bool{101: true, 102: true, 103: true}
	}
	require.Equal(t, want, firsts)
}

func TestCollectHierarchicalTrajectoryUsesActivationObservation(t *testing.T) {
	for _, report := range []bool{true, false} {
		rng := rand.New(rand.NewPCG(1, 2))
		cfg := Config{NumSubgoals: 2, SubgoalInterval: 3, MetaHiddenSize: 4, SubHiddenSize: 4, MetaLearningRate: 0.01, SubLearningRate: 0.01}
		metaParams, subParams := testHierarchicalParams(rng, cfg, 2, 2)
		envFactory := reinforce.EnvFactory(func(*rand.Rand) (rl.Environment, error) {
			return &activationObserverEnv{report: report}, nil
		})
		rollout, err := collectHierarchicalTrajectory(context.Background(), metaParams, subParams, cfg, envFactory, 7, rng)
		require.NoError(t, err)

		var metaObs []rl.Observation
		for _, tr := range rollout.MetaRollout.Episode.Transitions {
			metaObs = append(metaObs, tr.Observation)
		}
		var segments [][]rl.Transition
		for _, rs := range rollout.SubRollouts {
			for _, r := range rs {
				segments = append(segments, r.Episode.Transitions)
			}
		}
		checkActivationObservations(t, report, metaObs, segments)
	}
}

func TestCollectHierarchicalRecurrentTrajectoryUsesActivationObservation(t *testing.T) {
	for _, report := range []bool{true, false} {
		rng := rand.New(rand.NewPCG(1, 2))
		cfg := Config{NumSubgoals: 2, SubgoalInterval: 3, MetaHiddenSize: 4, SubHiddenSize: 4, MetaLearningRate: 0.01, SubLearningRate: 0.01}
		metaParams, subParams := testHierarchicalRecurrentParams(rng, cfg, 2, 2)
		envFactory := reinforce.EnvFactory(func(*rand.Rand) (rl.Environment, error) {
			return &activationObserverEnv{report: report}, nil
		})
		rollout, err := collectHierarchicalRecurrentTrajectory(context.Background(), metaParams, subParams, cfg, envFactory, 7, rng)
		require.NoError(t, err)

		var metaObs []rl.Observation
		for _, tr := range rollout.MetaRollout.Episode.Transitions {
			metaObs = append(metaObs, tr.Observation)
		}
		var segments [][]rl.Transition
		for _, rs := range rollout.SubRollouts {
			for _, r := range rs {
				segments = append(segments, r.Episode.Transitions)
			}
		}
		checkActivationObservations(t, report, metaObs, segments)
	}
}
