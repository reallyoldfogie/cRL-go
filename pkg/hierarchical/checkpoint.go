package hierarchical

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"github.com/reallyoldfogie/cRL-go/pkg/mat"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
)

// CheckpointSchemaVersion identifies the on-disk shape of a saved
// hierarchical checkpoint. Like pkg/actorcritic's identically-named
// type, this package has no pre-versioning checkpoints to stay
// backward compatible with, so Load always requires and validates it.
type CheckpointSchemaVersion int

// checkpointSchemaVersionCurrent is the schema version Save writes.
//
// Version 3 is a breaking format change from version 2: each network's
// checkpoint entry now holds two independent trunkCheckpointData blobs
// (Policy and Value) rather than one shared Hidden/Wpi/Wv, mirroring
// Trainer's migration from one shared-trunk actorcritic.Params per
// stream to split ppo.ActorCriticParams (Policy/Value as fully
// independent networks — see Trainer's own doc comment for why). A
// version-1 or version-2 checkpoint has no way to reconstruct
// independent Policy/Value weights (both heads shared every hidden
// layer, so there is nothing to split without inventing values that
// were never trained) and is rejected by Load with a clear
// "please retrain" error, rather than migrated — see
// docs/plans/21-hierarchical-recurrence-and-configurable-depth.md.
const checkpointSchemaVersionCurrent CheckpointSchemaVersion = 3

// hiddenLayerData mirrors pkg/actorcritic's identically-named type
// (duplicated rather than shared, for the same reason this package's
// other checkpoint types already are — see this file's other doc
// comments): the on-disk JSON representation of one hidden Layer's
// flattened weight/bias data.
type hiddenLayerData struct {
	W []float32 `json:"w"`
	B []float32 `json:"b"`
}

// trunkCheckpointData is the on-disk JSON representation of one
// actorcritic.Params branch's (a network's Policy or Value) layer sizes
// and weight/bias data, reusing the same field layout as
// pkg/actorcritic.checkpointData. Named "trunk" (rather than "network")
// now that one *network* checkpoint entry (networkCheckpointData below)
// needs two of these.
type trunkCheckpointData struct {
	InputSize  int `json:"input_size"`
	HiddenSize int `json:"hidden_size"`
	OutputSize int `json:"output_size"`

	Hidden []hiddenLayerData `json:"hidden"`

	Wpi []float32 `json:"wpi"`
	Bpi []float32 `json:"bpi"`
	Wv  []float32 `json:"wv"`
	Bv  []float32 `json:"bv"`

	// SlotEncoders are the trunk's learned slot encoders, absent without
	// them (actorcritic slot_encoder.go). InputSize stays the observation
	// length.
	SlotEncoders []actorcritic.SlotEncoderData `json:"slot_encoders,omitempty"`
}

// networkCheckpointData is the on-disk JSON representation of one
// stream's (the meta-controller's or one sub-policy's) full
// ppo.ActorCriticParams: its independent Policy and Value trunks. It
// carries no EnvironmentID/Metadata of its own — checkpointData below
// carries those once for the whole N+1-stream generation.
type networkCheckpointData struct {
	Policy trunkCheckpointData `json:"policy"`
	Value  trunkCheckpointData `json:"value"`
}

// checkpointData is the on-disk JSON representation of a Trainer's
// full N+1-network state: the meta-controller's and every sub-policy's
// weights, saved as one atomic document rather than N+1 independent
// files, so a generation can never be resumed from a mix of checkpoints
// saved at different epochs. See
// docs/archive/plans/14-hierarchical-checkpointing.md for why this
// shape was chosen over per-network files. Subs is ordered by
// ascending Subgoal (0, 1, ..., NumSubgoals-1), so Load can reconstruct
// the map without needing a subgoal index embedded in each element.
type checkpointData struct {
	SchemaVersion CheckpointSchemaVersion `json:"schema_version"`
	EnvironmentID string                  `json:"environment_id"`
	// NumSubgoals is validated on Load in addition to EnvironmentID:
	// a checkpoint's per-subgoal network shapes depend on it, so
	// resuming with a different -num-subgoals than a checkpoint was
	// trained with must be rejected outright rather than silently
	// producing mismatched shapes.
	NumSubgoals int                 `json:"num_subgoals"`
	Metadata    checkpoint.Metadata `json:"metadata"`

	Meta networkCheckpointData   `json:"meta"`
	Subs []networkCheckpointData `json:"subs"`
}

// toTrunkData copies p's layer sizes and weight/bias data into the
// on-disk representation used by Save.
func toTrunkData(p *actorcritic.Params) trunkCheckpointData {
	hidden := make([]hiddenLayerData, len(p.Hidden))
	for i, layer := range p.Hidden {
		hidden[i] = hiddenLayerData{W: layer.W.Data, B: layer.B.Data}
	}

	return trunkCheckpointData{
		InputSize:  p.InputSize(),
		HiddenSize: p.HiddenSize(),
		OutputSize: p.OutputSize(),
		Hidden:     hidden,
		Wpi:        p.Wpi.Data,
		Bpi:        p.Bpi.Data,
		Wv:         p.Wv.Data,
		Bv:         p.Bv.Data,

		SlotEncoders: p.EncoderCheckpointData(),
	}
}

// toNetworkData converts params' Policy and Value branches into the
// on-disk representation used by Save.
func toNetworkData(params *ppo.ActorCriticParams) networkCheckpointData {
	return networkCheckpointData{
		Policy: toTrunkData(params.Policy),
		Value:  toTrunkData(params.Value),
	}
}

// networkField pairs a saved flat data slice with the matrix it should
// be copied into, for the shape-validated copy loop in trunkFromData,
// mirroring pkg/actorcritic.checkpointField.
type networkField struct {
	name string
	dst  *mat.Matrix
	src  []float32
}

// trunkFromData reconstructs an actorcritic.Params from data, rejecting
// it if any saved matrix's data doesn't match the shape implied by
// data's saved layer sizes (e.g. a truncated or hand-edited file).
// branchName (e.g. "meta-controller policy" or "sub-policy 2 value")
// identifies which network and branch a shape-mismatch error refers to.
func trunkFromData(data trunkCheckpointData, branchName string) (*actorcritic.Params, error) {
	if len(data.Hidden) == 0 {
		return nil, fmt.Errorf("hierarchical: loading checkpoint: %s has no hidden layers", branchName)
	}

	encoders, err := actorcritic.EncodersFromCheckpointData(data.SlotEncoders, data.InputSize)
	if err != nil {
		return nil, fmt.Errorf("hierarchical: loading checkpoint: %s: %w", branchName, err)
	}

	hidden := make([]actorcritic.Layer, len(data.Hidden))
	for i, layerData := range data.Hidden {
		fanIn := data.HiddenSize
		if i == 0 {
			fanIn = actorcritic.TrunkInputSizeFor(data.InputSize, encoders)
		}
		w := mat.New(data.HiddenSize, fanIn)
		b := mat.New(data.HiddenSize, 1)
		if err := copyNetworkField(networkField{name: fmt.Sprintf("hidden[%d].w", i), dst: w, src: layerData.W}, branchName); err != nil {
			return nil, err
		}
		if err := copyNetworkField(networkField{name: fmt.Sprintf("hidden[%d].b", i), dst: b, src: layerData.B}, branchName); err != nil {
			return nil, err
		}
		hidden[i] = actorcritic.Layer{W: w, B: b}
	}

	valueHeadSize := 1
	params := &actorcritic.Params{
		Hidden:   hidden,
		Wpi:      mat.New(data.OutputSize, data.HiddenSize),
		Bpi:      mat.New(data.OutputSize, 1),
		Wv:       mat.New(valueHeadSize, data.HiddenSize),
		Bv:       mat.New(valueHeadSize, 1),
		Encoders: encoders,
	}

	for _, field := range []networkField{
		{name: "wpi", dst: params.Wpi, src: data.Wpi},
		{name: "bpi", dst: params.Bpi, src: data.Bpi},
		{name: "wv", dst: params.Wv, src: data.Wv},
		{name: "bv", dst: params.Bv, src: data.Bv},
	} {
		if err := copyNetworkField(field, branchName); err != nil {
			return nil, err
		}
	}
	return params, nil
}

// fromNetworkData reconstructs a ppo.ActorCriticParams from data's
// independent Policy and Value trunks. networkName (e.g.
// "meta-controller" or "sub-policy 2") identifies which network a
// shape-mismatch error refers to.
func fromNetworkData(data networkCheckpointData, networkName string) (*ppo.ActorCriticParams, error) {
	policy, err := trunkFromData(data.Policy, networkName+" policy")
	if err != nil {
		return nil, err
	}
	value, err := trunkFromData(data.Value, networkName+" value")
	if err != nil {
		return nil, err
	}
	return &ppo.ActorCriticParams{Policy: policy, Value: value}, nil
}

// copyNetworkField copies f.src into f.dst, rejecting the checkpoint if
// the saved data's length doesn't match the matrix's shape.
func copyNetworkField(f networkField, networkName string) error {
	if len(f.src) != len(f.dst.Data) {
		return fmt.Errorf(
			"hierarchical: loading checkpoint: %s %s has %d values, want %d",
			networkName, f.name, len(f.src), len(f.dst.Data),
		)
	}
	copy(f.dst.Data, f.src)
	return nil
}

// Save writes tr's meta-controller's and every sub-policy's weights to
// w as one atomic JSON document, tagged with environmentID and
// metadata, so a future Load call can reject restoring this checkpoint
// into an incompatible environment or subgoal count, and a resuming
// trainer can continue its counters from where this checkpoint left
// off. See Load for the corresponding read path.
func (tr *Trainer) Save(w io.Writer, environmentID string, metadata checkpoint.Metadata) error {
	subs := make([]networkCheckpointData, tr.cfg.NumSubgoals)
	for i := range tr.cfg.NumSubgoals {
		subs[i] = toNetworkData(tr.subParams[Subgoal(i)])
	}

	data := checkpointData{
		SchemaVersion: checkpointSchemaVersionCurrent,
		EnvironmentID: environmentID,
		NumSubgoals:   tr.cfg.NumSubgoals,
		Metadata:      metadata,
		Meta:          toNetworkData(tr.metaParams),
		Subs:          subs,
	}

	if err := json.NewEncoder(w).Encode(data); err != nil {
		return fmt.Errorf("hierarchical: saving checkpoint: %w", err)
	}
	return nil
}

// Load reads a checkpoint previously written by Trainer.Save from r,
// returning the reconstructed meta-controller and sub-policy
// ppo.ActorCriticParams (ready to pass to New via InitialParams) plus
// the checkpoint's saved run-progress Metadata. It rejects a checkpoint
// whose EnvironmentID doesn't match expectedEnvironmentID or whose
// saved subgoal count doesn't match expectedNumSubgoals.
//
// A checkpoint saved before the split-Policy/Value schema bump
// (version 1 or 2 — see checkpointSchemaVersionCurrent's doc comment)
// is rejected outright: there is no way to reconstruct independent
// Policy/Value weights from a shared-trunk checkpoint without
// inventing values that were never trained.
func Load(r io.Reader, expectedEnvironmentID string, expectedNumSubgoals int) (*ppo.ActorCriticParams, map[Subgoal]*ppo.ActorCriticParams, checkpoint.Metadata, error) {
	var data checkpointData
	if err := json.NewDecoder(r).Decode(&data); err != nil {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf("hierarchical: loading checkpoint: %w", err)
	}

	if data.SchemaVersion != checkpointSchemaVersionCurrent {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf(
			"hierarchical: loading checkpoint: unsupported schema version %d (want %d; a checkpoint saved before the split-Policy/Value schema bump cannot be loaded — please retrain)",
			data.SchemaVersion, checkpointSchemaVersionCurrent,
		)
	}

	if data.EnvironmentID != expectedEnvironmentID {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf(
			"hierarchical: loading checkpoint: saved for environment %q, want %q",
			data.EnvironmentID, expectedEnvironmentID,
		)
	}
	if data.NumSubgoals != expectedNumSubgoals {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf(
			"hierarchical: loading checkpoint: saved with %d subgoals, want %d",
			data.NumSubgoals, expectedNumSubgoals,
		)
	}
	if len(data.Subs) != data.NumSubgoals {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf(
			"hierarchical: loading checkpoint: has %d sub-policies, want %d",
			len(data.Subs), data.NumSubgoals,
		)
	}

	metaParams, err := fromNetworkData(data.Meta, "meta-controller")
	if err != nil {
		return nil, nil, checkpoint.Metadata{}, err
	}

	subParams := make(map[Subgoal]*ppo.ActorCriticParams, data.NumSubgoals)
	for i, subData := range data.Subs {
		params, err := fromNetworkData(subData, fmt.Sprintf("sub-policy %d", i))
		if err != nil {
			return nil, nil, checkpoint.Metadata{}, err
		}
		subParams[Subgoal(i)] = params
	}

	return metaParams, subParams, data.Metadata, nil
}

// SaveFile is a convenience wrapper around Save that writes to the file
// at path, creating or truncating it as needed.
func (tr *Trainer) SaveFile(path string, environmentID string, metadata checkpoint.Metadata) error {
	file, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("hierarchical: saving checkpoint: %w", err)
	}

	if err := tr.Save(file, environmentID, metadata); err != nil {
		_ = file.Close()
		return err
	}

	if err := file.Close(); err != nil {
		return fmt.Errorf("hierarchical: saving checkpoint: %w", err)
	}
	return nil
}

// LoadFile is a convenience wrapper around Load that reads from the
// file at path.
func LoadFile(path string, expectedEnvironmentID string, expectedNumSubgoals int) (*ppo.ActorCriticParams, map[Subgoal]*ppo.ActorCriticParams, checkpoint.Metadata, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf("hierarchical: loading checkpoint: %w", err)
	}
	defer file.Close()

	return Load(file, expectedEnvironmentID, expectedNumSubgoals)
}
