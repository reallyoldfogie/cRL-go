// Command grow-hierarchical-subgoals grows an existing recurrent
// hierarchical checkpoint's subgoal count by a given amount, writing a
// new checkpoint ready to resume training from via
// `cmd/train-hierarchical -recurrent -checkpoint-in`.
//
// This is a pure offline surgery tool: it never connects to a real
// environment (see -obs-size/-action-space below), only reads one
// checkpoint file and writes another. See
// hierarchical.GrowRecurrentSubgoals for exactly what it does to the
// meta-controller and every sub-policy, and
// docs/plans/37-hierarchical-rl-task-autonomy.md (mc-rsi-trainer) for
// why this exists: growing the subgoal set to cover a newly-added task
// kind without a full cold-start retrain of the whole bundle.
//
// Every new subgoal's own sub-policy is still a cold start — nothing
// here teaches the environment what a new subgoal index should
// actually do; that is mc-agent/rlenvadapter-side integration work,
// entirely outside this tool's scope.
package main

import (
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"

	"github.com/reallyoldfogie/cRL-go/pkg/hierarchical"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		log.Fatal(err)
	}
}

func run(args []string) error {
	fs := flag.NewFlagSet("grow-hierarchical-subgoals", flag.ContinueOnError)

	checkpointIn := fs.String("checkpoint-in", "", "path to the existing recurrent hierarchical checkpoint to grow (required)")
	checkpointOut := fs.String("checkpoint-out", "", "path to write the grown checkpoint to (required)")
	environmentID := fs.String("environment-id", "", "the exact EnvironmentID string -checkpoint-in was saved with, and -checkpoint-out will be saved with again (required — see hierarchical.RecurrentLoadFile)")
	obsSize := fs.Int("obs-size", 0, "the environment's ObservationSize() the checkpoint was trained against (required; no environment is ever built here, so this can't be read automatically)")
	actionSpace := fs.Int("action-space", 0, "the environment's ActionSpace() the checkpoint was trained against (required)")
	numSubgoals := fs.Int("num-subgoals", 0, "the checkpoint's current (pre-growth) number of subgoals (required)")
	addSubgoals := fs.Int("add-subgoals", 1, "how many new subgoals to add")
	subgoalInterval := fs.Int("subgoal-interval", 8, "environment steps between meta-controller decisions (carried into the grown checkpoint's own Config for the next training run; not used by growth itself)")
	metaHiddenSize := fs.Int("meta-hidden-size", 16, "meta-controller hidden layer width (must match -checkpoint-in's own)")
	subHiddenSize := fs.Int("sub-hidden-size", 16, "sub-policy hidden layer width (must match -checkpoint-in's own)")
	metaLearningRate := fs.Float64("meta-learning-rate", 0.003, "meta-controller Adam learning rate (carried into the grown checkpoint's own Config)")
	subLearningRate := fs.Float64("sub-learning-rate", 0.003, "sub-policy Adam learning rate (carried into the grown checkpoint's own Config)")
	metaNumHiddenLayers := fs.Int("meta-num-hidden-layers", 2, "meta-controller hidden layer depth (carried into the grown checkpoint's own Config)")
	subNumHiddenLayers := fs.Int("sub-num-hidden-layers", 2, "sub-policy hidden layer depth (must match -checkpoint-in's own)")
	metaChunkLen := fs.Int("meta-chunk-len", 4, "meta-controller's fixed BPTT chunk length (carried into the grown checkpoint's own Config)")
	seed := fs.Int64("seed", 1, "seed for the new subgoals' cold-start initialization and the meta-controller's new policy-head rows")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if *checkpointIn == "" || *checkpointOut == "" || *environmentID == "" {
		return fmt.Errorf("grow-hierarchical-subgoals: -checkpoint-in, -checkpoint-out, and -environment-id are all required")
	}
	if *obsSize <= 0 || *actionSpace <= 0 {
		return fmt.Errorf("grow-hierarchical-subgoals: -obs-size and -action-space must both be positive")
	}
	if *numSubgoals <= 0 {
		return fmt.Errorf("grow-hierarchical-subgoals: -num-subgoals must be positive")
	}

	cfg := hierarchical.Config{
		NumSubgoals:         *numSubgoals,
		SubgoalInterval:     *subgoalInterval,
		MetaHiddenSize:      *metaHiddenSize,
		SubHiddenSize:       *subHiddenSize,
		MetaLearningRate:    float32(*metaLearningRate),
		SubLearningRate:     float32(*subLearningRate),
		MetaNumHiddenLayers: *metaNumHiddenLayers,
		SubNumHiddenLayers:  *subNumHiddenLayers,
		MetaChunkLen:        *metaChunkLen,
	}
	if err := cfg.Validate(); err != nil {
		return fmt.Errorf("grow-hierarchical-subgoals: %w", err)
	}

	meta, subs, metadata, err := hierarchical.RecurrentLoadFile(*checkpointIn, *environmentID, *numSubgoals)
	if err != nil {
		return fmt.Errorf("grow-hierarchical-subgoals: loading %s: %w", *checkpointIn, err)
	}

	rng := rand.New(rand.NewPCG(uint64(*seed), uint64(*seed)))
	grown, newCfg, err := hierarchical.GrowRecurrentSubgoals(&hierarchical.RecurrentInitialParams{Meta: meta, Subs: subs}, cfg, *addSubgoals, *obsSize, *actionSpace, rng)
	if err != nil {
		return fmt.Errorf("grow-hierarchical-subgoals: %w", err)
	}

	if err := hierarchical.SaveRecurrentInitialParamsFile(*checkpointOut, grown, newCfg.NumSubgoals, *environmentID, metadata); err != nil {
		return fmt.Errorf("grow-hierarchical-subgoals: saving %s: %w", *checkpointOut, err)
	}

	fmt.Printf("grew %d -> %d subgoals; wrote %s\n", *numSubgoals, newCfg.NumSubgoals, *checkpointOut)
	fmt.Printf("resume training with: -recurrent -num-subgoals %d -subgoal-interval %d -meta-hidden-size %d -sub-hidden-size %d -meta-learning-rate %g -sub-learning-rate %g -meta-num-hidden-layers %d -sub-num-hidden-layers %d -meta-chunk-len %d -checkpoint-in %s\n",
		newCfg.NumSubgoals, newCfg.SubgoalInterval, newCfg.MetaHiddenSize, newCfg.SubHiddenSize, newCfg.MetaLearningRate, newCfg.SubLearningRate, newCfg.MetaNumHiddenLayers, newCfg.SubNumHiddenLayers, newCfg.MetaChunkLen, *checkpointOut)

	return nil
}
