package hierarchical

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"github.com/reallyoldfogie/cRL-go/pkg/mat"
)

// RecurrentCheckpointSchemaVersion identifies the on-disk shape of a
// saved recurrent hierarchical checkpoint — a wholly separate format
// from checkpointData's own CheckpointSchemaVersion (different file
// shape entirely, mirroring pkg/actorcritic's own
// RecurrentCheckpointSchemaVersion/CheckpointSchemaVersion split), not a
// newer version of the same one: this is checkpoint.go's "third
// variant" docs/plans/21-hierarchical-recurrence-and-configurable-depth.md's
// Part B describes, additive alongside the existing plain
// Save/Load, not replacing them.
type RecurrentCheckpointSchemaVersion int

// recurrentCheckpointSchemaVersionCurrent is the only schema version
// this file has ever written — there is no pre-existing recurrent
// hierarchical checkpoint format to stay backward compatible with.
const recurrentCheckpointSchemaVersionCurrent RecurrentCheckpointSchemaVersion = 1

// recurrentLSTMLayerData mirrors pkg/actorcritic's identically-shaped,
// unexported lstmLayerData (recurrent_checkpoint.go): the on-disk JSON
// representation of one actorcritic.LSTMLayer's flattened weight/bias
// data. Duplicated here for the same reason this package's other
// checkpoint types already are — see networkCheckpointData's own doc
// comment.
type recurrentLSTMLayerData struct {
	WxF []float32 `json:"wxf"`
	WhF []float32 `json:"whf"`
	BF  []float32 `json:"bf"`
	WxI []float32 `json:"wxi"`
	WhI []float32 `json:"whi"`
	BI  []float32 `json:"bi"`
	WxO []float32 `json:"wxo"`
	WhO []float32 `json:"who"`
	BO  []float32 `json:"bo"`
	WxG []float32 `json:"wxg"`
	WhG []float32 `json:"whg"`
	BG  []float32 `json:"bg"`
}

// recurrentTrunkData is one actorcritic.RecurrentParams branch's (policy
// or value) MLP trunk, the same Hidden/Wpi/Bpi/Wv/Bv shape
// networkCheckpointData already uses for a plain actorcritic.Params.
type recurrentTrunkData struct {
	Hidden []hiddenLayerData `json:"hidden"`
	Wpi    []float32         `json:"wpi"`
	Bpi    []float32         `json:"bpi"`
	Wv     []float32         `json:"wv"`
	Bv     []float32         `json:"bv"`

	SlotEncoders []actorcritic.SlotEncoderData `json:"slot_encoders,omitempty"`
}

// recurrentNetworkCheckpointData is the on-disk JSON representation of
// one actorcritic.RecurrentParams: its policy and value trunks (each a
// recurrentTrunkData) and their respective LSTM layers. Every
// actorcritic.RecurrentParams this package ever constructs (via
// actorcritic.NewRecurrentParams, or reconstructed by
// fromRecurrentNetworkData below) always populates PolicyTrunk/
// ValueTrunk/PolicyLSTM/ValueLSTM, so — unlike
// pkg/actorcritic/recurrent_checkpoint.go, which also supports an older,
// single-shared-trunk-and-LSTM checkpoint shape — there is nothing to
// migrate here.
type recurrentNetworkCheckpointData struct {
	InputSize  int `json:"input_size"`
	HiddenSize int `json:"hidden_size"`
	OutputSize int `json:"output_size"`

	Policy     *recurrentTrunkData     `json:"policy"`
	Value      *recurrentTrunkData     `json:"value"`
	PolicyLSTM *recurrentLSTMLayerData `json:"policy_lstm"`
	ValueLSTM  *recurrentLSTMLayerData `json:"value_lstm"`
}

// recurrentCheckpointData is the on-disk JSON representation of a
// RecurrentTrainer's full N+1-network state, mirroring checkpointData's
// own doc comment (one atomic document, Subs ordered by ascending
// Subgoal) but for recurrentNetworkCheckpointData instead of
// networkCheckpointData.
type recurrentCheckpointData struct {
	SchemaVersion RecurrentCheckpointSchemaVersion `json:"schema_version"`
	EnvironmentID string                           `json:"environment_id"`
	NumSubgoals   int                              `json:"num_subgoals"`
	Metadata      checkpoint.Metadata              `json:"metadata"`

	Meta recurrentNetworkCheckpointData   `json:"meta"`
	Subs []recurrentNetworkCheckpointData `json:"subs"`
}

// recurrentTrunkDataFromParams converts one actorcritic.Params branch
// (p.PolicyTrunk or p.ValueTrunk) to its on-disk shape.
func recurrentTrunkDataFromParams(p *actorcritic.Params) *recurrentTrunkData {
	hidden := make([]hiddenLayerData, len(p.Hidden))
	for i, layer := range p.Hidden {
		hidden[i] = hiddenLayerData{W: layer.W.Data, B: layer.B.Data}
	}
	return &recurrentTrunkData{Hidden: hidden, Wpi: p.Wpi.Data, Bpi: p.Bpi.Data, Wv: p.Wv.Data, Bv: p.Bv.Data, SlotEncoders: p.EncoderCheckpointData()}
}

// recurrentLSTMDataFromLayer converts one actorcritic.LSTMLayer to its
// on-disk shape.
func recurrentLSTMDataFromLayer(l *actorcritic.LSTMLayer) *recurrentLSTMLayerData {
	return &recurrentLSTMLayerData{
		WxF: l.WxF.Data, WhF: l.WhF.Data, BF: l.BF.Data,
		WxI: l.WxI.Data, WhI: l.WhI.Data, BI: l.BI.Data,
		WxO: l.WxO.Data, WhO: l.WhO.Data, BO: l.BO.Data,
		WxG: l.WxG.Data, WhG: l.WhG.Data, BG: l.BG.Data,
	}
}

// toRecurrentNetworkData copies p's policy and value branches' layer
// sizes and weight/bias data into the on-disk representation used by
// RecurrentTrainer.Save.
func toRecurrentNetworkData(p *actorcritic.RecurrentParams) recurrentNetworkCheckpointData {
	return recurrentNetworkCheckpointData{
		InputSize:  p.InputSize(),
		HiddenSize: p.HiddenSize(),
		OutputSize: p.OutputSize(),
		Policy:     recurrentTrunkDataFromParams(p.PolicyTrunk),
		Value:      recurrentTrunkDataFromParams(p.ValueTrunk),
		PolicyLSTM: recurrentLSTMDataFromLayer(p.PolicyLSTM),
		ValueLSTM:  recurrentLSTMDataFromLayer(p.ValueLSTM),
	}
}

// recurrentTrunkFromData reconstructs one branch's actorcritic.Params by
// reusing trunkFromData's existing shape-validated copy logic
// (checkpoint.go), rather than duplicating it a third time.
func recurrentTrunkFromData(data *recurrentTrunkData, inputSize, hiddenSize, outputSize int, networkName string) (*actorcritic.Params, error) {
	return trunkFromData(trunkCheckpointData{
		InputSize: inputSize, HiddenSize: hiddenSize, OutputSize: outputSize,
		Hidden: data.Hidden, Wpi: data.Wpi, Bpi: data.Bpi, Wv: data.Wv, Bv: data.Bv,
		SlotEncoders: data.SlotEncoders,
	}, networkName)
}

// recurrentLSTMFromData reconstructs an actorcritic.LSTMLayer from data,
// every gate's weights sized hiddenSize x hiddenSize, rejecting the
// checkpoint if any saved matrix's data doesn't match that shape —
// mirroring fromNetworkData's own per-field validation, reusing
// checkpoint.go's existing networkField/copyNetworkField helpers.
func recurrentLSTMFromData(data recurrentLSTMLayerData, hiddenSize int, networkName string) (*actorcritic.LSTMLayer, error) {
	l := &actorcritic.LSTMLayer{
		WxF: mat.New(hiddenSize, hiddenSize), WhF: mat.New(hiddenSize, hiddenSize), BF: mat.New(hiddenSize, 1),
		WxI: mat.New(hiddenSize, hiddenSize), WhI: mat.New(hiddenSize, hiddenSize), BI: mat.New(hiddenSize, 1),
		WxO: mat.New(hiddenSize, hiddenSize), WhO: mat.New(hiddenSize, hiddenSize), BO: mat.New(hiddenSize, 1),
		WxG: mat.New(hiddenSize, hiddenSize), WhG: mat.New(hiddenSize, hiddenSize), BG: mat.New(hiddenSize, 1),
	}

	for _, field := range []networkField{
		{name: "lstm.wxf", dst: l.WxF, src: data.WxF}, {name: "lstm.whf", dst: l.WhF, src: data.WhF}, {name: "lstm.bf", dst: l.BF, src: data.BF},
		{name: "lstm.wxi", dst: l.WxI, src: data.WxI}, {name: "lstm.whi", dst: l.WhI, src: data.WhI}, {name: "lstm.bi", dst: l.BI, src: data.BI},
		{name: "lstm.wxo", dst: l.WxO, src: data.WxO}, {name: "lstm.who", dst: l.WhO, src: data.WhO}, {name: "lstm.bo", dst: l.BO, src: data.BO},
		{name: "lstm.wxg", dst: l.WxG, src: data.WxG}, {name: "lstm.whg", dst: l.WhG, src: data.WhG}, {name: "lstm.bg", dst: l.BG, src: data.BG},
	} {
		if err := copyNetworkField(field, networkName); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// fromRecurrentNetworkData reconstructs an actorcritic.RecurrentParams
// from data, rejecting it if the policy/value trunk or LSTM data is
// missing or any saved matrix's data doesn't match the shape implied by
// data's saved layer sizes.
func fromRecurrentNetworkData(data recurrentNetworkCheckpointData, networkName string) (*actorcritic.RecurrentParams, error) {
	if data.Policy == nil || data.Value == nil || data.PolicyLSTM == nil || data.ValueLSTM == nil {
		return nil, fmt.Errorf("hierarchical: loading recurrent checkpoint: %s is missing policy/value trunk or LSTM data", networkName)
	}

	policy, err := recurrentTrunkFromData(data.Policy, data.InputSize, data.HiddenSize, data.OutputSize, networkName+" policy trunk")
	if err != nil {
		return nil, err
	}
	value, err := recurrentTrunkFromData(data.Value, data.InputSize, data.HiddenSize, data.OutputSize, networkName+" value trunk")
	if err != nil {
		return nil, err
	}
	policyLSTM, err := recurrentLSTMFromData(*data.PolicyLSTM, data.HiddenSize, networkName+" policy LSTM")
	if err != nil {
		return nil, err
	}
	valueLSTM, err := recurrentLSTMFromData(*data.ValueLSTM, data.HiddenSize, networkName+" value LSTM")
	if err != nil {
		return nil, err
	}

	return &actorcritic.RecurrentParams{
		Trunk: policy, LSTM: policyLSTM,
		PolicyTrunk: policy, ValueTrunk: value,
		PolicyLSTM: policyLSTM, ValueLSTM: valueLSTM,
	}, nil
}

// Save writes tr's meta-controller's and every sub-policy's recurrent
// weights to w as one atomic JSON document, mirroring Trainer.Save's own
// doc comment exactly, but for actorcritic.RecurrentParams.
func (tr *RecurrentTrainer) Save(w io.Writer, environmentID string, metadata checkpoint.Metadata) error {
	return SaveRecurrentInitialParams(w, &RecurrentInitialParams{Meta: tr.metaParams, Subs: tr.subParams}, tr.cfg.NumSubgoals, environmentID, metadata)
}

// SaveRecurrentInitialParams writes initial's meta-controller's and
// every sub-policy's recurrent weights to w as one atomic JSON document,
// in exactly the shape RecurrentTrainer.Save/RecurrentLoad(File) use —
// factored out from Save so a caller holding a RecurrentInitialParams
// that never went through NewRecurrent (e.g.
// GrowRecurrentSubgoals' own result) can still write a loadable
// checkpoint without first having to construct a live trainer purely to
// call a method on it, which would otherwise require building a real
// environment just to write a file.
//
// numSubgoals is initial.Subs' own length, passed separately (as
// RecurrentTrainer.Save does, from tr.cfg.NumSubgoals) so this can
// report a clear error rather than silently writing a mismatched
// NumSubgoals/len(Subs) pair.
func SaveRecurrentInitialParams(w io.Writer, initial *RecurrentInitialParams, numSubgoals int, environmentID string, metadata checkpoint.Metadata) error {
	if len(initial.Subs) != numSubgoals {
		return fmt.Errorf("hierarchical: saving recurrent checkpoint: have %d sub-policy params, want %d", len(initial.Subs), numSubgoals)
	}

	subs := make([]recurrentNetworkCheckpointData, numSubgoals)
	for i := range numSubgoals {
		subgoal := Subgoal(i)
		params, ok := initial.Subs[subgoal]
		if !ok {
			return fmt.Errorf("hierarchical: saving recurrent checkpoint: missing sub-policy params for subgoal %d", i)
		}
		subs[i] = toRecurrentNetworkData(params)
	}

	data := recurrentCheckpointData{
		SchemaVersion: recurrentCheckpointSchemaVersionCurrent,
		EnvironmentID: environmentID,
		NumSubgoals:   numSubgoals,
		Metadata:      metadata,
		Meta:          toRecurrentNetworkData(initial.Meta),
		Subs:          subs,
	}

	if err := json.NewEncoder(w).Encode(data); err != nil {
		return fmt.Errorf("hierarchical: saving recurrent checkpoint: %w", err)
	}
	return nil
}

// SaveRecurrentInitialParamsFile is a convenience wrapper around
// SaveRecurrentInitialParams that writes to the file at path, creating
// or truncating it as needed — mirroring SaveFile's own doc comment.
func SaveRecurrentInitialParamsFile(path string, initial *RecurrentInitialParams, numSubgoals int, environmentID string, metadata checkpoint.Metadata) error {
	file, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("hierarchical: saving recurrent checkpoint: %w", err)
	}

	if err := SaveRecurrentInitialParams(file, initial, numSubgoals, environmentID, metadata); err != nil {
		_ = file.Close()
		return err
	}

	if err := file.Close(); err != nil {
		return fmt.Errorf("hierarchical: saving recurrent checkpoint: %w", err)
	}
	return nil
}

// RecurrentLoad reads a checkpoint previously written by
// RecurrentTrainer.Save from r, returning the reconstructed
// meta-controller and sub-policy RecurrentParams (ready to pass to
// NewRecurrent via RecurrentInitialParams) plus the checkpoint's saved
// run-progress Metadata — mirroring Load's own doc comment exactly.
func RecurrentLoad(r io.Reader, expectedEnvironmentID string, expectedNumSubgoals int) (*actorcritic.RecurrentParams, map[Subgoal]*actorcritic.RecurrentParams, checkpoint.Metadata, error) {
	var data recurrentCheckpointData
	if err := json.NewDecoder(r).Decode(&data); err != nil {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf("hierarchical: loading recurrent checkpoint: %w", err)
	}

	if data.SchemaVersion != recurrentCheckpointSchemaVersionCurrent {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf(
			"hierarchical: loading recurrent checkpoint: unsupported schema version %d",
			data.SchemaVersion,
		)
	}
	if data.EnvironmentID != expectedEnvironmentID {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf(
			"hierarchical: loading recurrent checkpoint: saved for environment %q, want %q",
			data.EnvironmentID, expectedEnvironmentID,
		)
	}
	if data.NumSubgoals != expectedNumSubgoals {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf(
			"hierarchical: loading recurrent checkpoint: saved with %d subgoals, want %d",
			data.NumSubgoals, expectedNumSubgoals,
		)
	}
	if len(data.Subs) != data.NumSubgoals {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf(
			"hierarchical: loading recurrent checkpoint: has %d sub-policies, want %d",
			len(data.Subs), data.NumSubgoals,
		)
	}

	metaParams, err := fromRecurrentNetworkData(data.Meta, "meta-controller")
	if err != nil {
		return nil, nil, checkpoint.Metadata{}, err
	}

	subParams := make(map[Subgoal]*actorcritic.RecurrentParams, data.NumSubgoals)
	for i, subData := range data.Subs {
		params, err := fromRecurrentNetworkData(subData, fmt.Sprintf("sub-policy %d", i))
		if err != nil {
			return nil, nil, checkpoint.Metadata{}, err
		}
		subParams[Subgoal(i)] = params
	}

	return metaParams, subParams, data.Metadata, nil
}

// SaveFile is a convenience wrapper around Save that writes to the file
// at path, creating or truncating it as needed.
func (tr *RecurrentTrainer) SaveFile(path string, environmentID string, metadata checkpoint.Metadata) error {
	file, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("hierarchical: saving recurrent checkpoint: %w", err)
	}

	if err := tr.Save(file, environmentID, metadata); err != nil {
		_ = file.Close()
		return err
	}

	if err := file.Close(); err != nil {
		return fmt.Errorf("hierarchical: saving recurrent checkpoint: %w", err)
	}
	return nil
}

// RecurrentLoadFile is a convenience wrapper around RecurrentLoad that
// reads from the file at path.
func RecurrentLoadFile(path string, expectedEnvironmentID string, expectedNumSubgoals int) (*actorcritic.RecurrentParams, map[Subgoal]*actorcritic.RecurrentParams, checkpoint.Metadata, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, nil, checkpoint.Metadata{}, fmt.Errorf("hierarchical: loading recurrent checkpoint: %w", err)
	}
	defer file.Close()

	return RecurrentLoad(file, expectedEnvironmentID, expectedNumSubgoals)
}
