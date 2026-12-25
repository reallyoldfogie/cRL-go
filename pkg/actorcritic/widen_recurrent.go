package actorcritic

import (
	"fmt"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/mat"
)

// Net2DeeperRecurrentNet is Net2DeeperNet for a RecurrentParams: both the
// policy and value trunks gain an extra hidden layer at atDepth,
// computing exactly the same function rp does on any input. Unlike
// Net2WiderRecurrentNet, no new math is needed here: the LSTM sits
// strictly after the trunk's last hidden layer (see RecurrentParams' own
// doc comment's diagram), so inserting a function-preserving identity
// layer anywhere inside the trunk — including the new boundary right
// before the LSTM, when atDepth == NumHiddenLayers() — never touches the
// LSTM's own shape or values at all. Neither LSTM is touched; both are
// cloned unchanged, mirroring ExpandRecurrentParams' own relationship to
// ExpandParams.
func Net2DeeperRecurrentNet(rp *RecurrentParams, atDepth int) (*RecurrentParams, error) {
	rp.mu.RLock()
	defer rp.mu.RUnlock()

	policy, err := Net2DeeperNet(rp.policyTrunk(), atDepth)
	if err != nil {
		return nil, fmt.Errorf("actorcritic: Net2DeeperRecurrentNet: policy trunk: %w", err)
	}
	value, err := Net2DeeperNet(rp.valueTrunk(), atDepth)
	if err != nil {
		return nil, fmt.Errorf("actorcritic: Net2DeeperRecurrentNet: value trunk: %w", err)
	}
	policyLSTM := rp.policyLSTM().clone()
	valueLSTM := rp.valueLSTM().clone()

	return &RecurrentParams{
		Trunk: policy, LSTM: policyLSTM,
		PolicyTrunk: policy, ValueTrunk: value,
		PolicyLSTM: policyLSTM, ValueLSTM: valueLSTM,
	}, nil
}

// Net2WiderRecurrentNet is Net2WiderNet for a RecurrentParams: both the
// policy and value trunks' hidden width, AND both LSTMs' hidden/cell
// state width, grow to newHiddenSize, computing the same function rp
// does on any input/incoming-(h,c), up to noiseStd of independent
// Gaussian noise on each newly-created unit (0 for exact preservation).
//
// This needs genuinely new logic, not just a wrapper around
// Net2WiderNet called on each trunk: the LSTM's hidden/cell state lives
// in the same conceptual unit space as the trunk's own hidden
// units — LSTM's HiddenSize is always constructed equal to the trunk's
// own HiddenSize (see NewRecurrentParams) — so a unit that gets cloned
// by widening must be cloned the SAME way on both sides of that
// boundary, or the two stop computing identical values and the whole
// transform stops being function-preserving. Concretely, for each
// branch (policy, value) independently, one widenMapping is drawn and
// reused for every boundary in that branch:
//   - the trunk's own Hidden layers (via widenHiddenLayers, exactly as
//     Net2WiderNet uses it);
//   - the LSTM's WxF/WxI/WxO/WxG, which consume the trunk's (now wider)
//     output: consumer-widen columns, then producer-widen rows (the
//     same mapTo/count throughout, so a genuinely new row's noise is the
//     only thing that ever breaks a tie);
//   - the LSTM's WhF/WhI/WhO/WhG, which consume hPrev — the LSTM's OWN
//     previous output, living in that same unit space: consumer-widen
//     columns, then producer-widen rows, with the same mapTo/count. This
//     is what keeps every clone of hPrev identical to its parent at
//     every timestep, inductively: a clone position's row/column weights
//     are themselves identical (up to the consumer split) to its
//     parent's, so if hPrev (and cPrev) are already clone-identical this
//     step, the gates and hOut/cOut this step are too;
//   - the LSTM's BF/BI/BO/BG: producer-widen only, same mapTo/count;
//   - the trunk's own Wpi/Wv heads: consumer-widen columns using the
//     SAME mapTo/count (they consume the LSTM's hOut, not the trunk's
//     own last hidden layer directly — see RecurrentParams' own forward-
//     pass diagram), which is exactly why Net2WiderNet cannot simply be
//     called on the trunk directly: it would draw its own, independent
//     mapping and widen Wpi/Wv against the trunk's own last hidden
//     layer, the wrong consumer once an LSTM sits in between.
//
// newHiddenSize must be strictly greater than rp.HiddenSize(); use
// RecurrentParams.Snapshot to copy a RecurrentParams without changing
// its size.
func Net2WiderRecurrentNet(rp *RecurrentParams, newHiddenSize int, noiseStd float32, rng *rand.Rand) (*RecurrentParams, error) {
	rp.mu.RLock()
	defer rp.mu.RUnlock()

	oldHiddenSize := rp.HiddenSize()
	if newHiddenSize <= oldHiddenSize {
		return nil, fmt.Errorf("actorcritic: Net2WiderRecurrentNet: newHiddenSize %d must be greater than the current hidden size %d", newHiddenSize, oldHiddenSize)
	}

	policy := widenRecurrentBranch(rp.policyTrunk(), rp.policyLSTM(), oldHiddenSize, newHiddenSize, noiseStd, rng)
	value := widenRecurrentBranch(rp.valueTrunk(), rp.valueLSTM(), oldHiddenSize, newHiddenSize, noiseStd, rng)

	return &RecurrentParams{
		Trunk: policy.trunk, LSTM: policy.lstm,
		PolicyTrunk: policy.trunk, ValueTrunk: value.trunk,
		PolicyLSTM: policy.lstm, ValueLSTM: value.lstm,
	}, nil
}

// widenBranch is one branch's (policy or value) widened trunk+LSTM pair —
// widenRecurrentBranch's own return shape, named only to avoid a
// four-value return.
type widenBranch struct {
	trunk *Params
	lstm  *LSTMLayer
}

// widenRecurrentBranch widens one branch (trunk+LSTM pair) of a
// RecurrentParams to newHiddenSize, drawing exactly one widenMapping and
// reusing it across every boundary — see Net2WiderRecurrentNet's own doc
// comment for the full reasoning.
func widenRecurrentBranch(trunk *Params, lstm *LSTMLayer, oldHiddenSize, newHiddenSize int, noiseStd float32, rng *rand.Rand) widenBranch {
	mapTo, count := widenMapping(rng, oldHiddenSize, newHiddenSize)

	hidden := widenHiddenLayers(trunk.Hidden, mapTo, count, noiseStd, rng)
	wpi := widenConsumerAxis(trunk.Wpi, mapTo, count)
	wv := widenConsumerAxis(trunk.Wv, mapTo, count)

	widenGate := func(wx, wh, b *mat.Matrix) (*mat.Matrix, *mat.Matrix, *mat.Matrix) {
		wx = widenProducerAxis(widenConsumerAxis(wx, mapTo, count), mapTo, noiseStd, rng)
		wh = widenProducerAxis(widenConsumerAxis(wh, mapTo, count), mapTo, noiseStd, rng)
		b = widenProducerAxis(b, mapTo, noiseStd, rng)
		return wx, wh, b
	}

	widenedLSTM := &LSTMLayer{}
	widenedLSTM.WxF, widenedLSTM.WhF, widenedLSTM.BF = widenGate(lstm.WxF, lstm.WhF, lstm.BF)
	widenedLSTM.WxI, widenedLSTM.WhI, widenedLSTM.BI = widenGate(lstm.WxI, lstm.WhI, lstm.BI)
	widenedLSTM.WxO, widenedLSTM.WhO, widenedLSTM.BO = widenGate(lstm.WxO, lstm.WhO, lstm.BO)
	widenedLSTM.WxG, widenedLSTM.WhG, widenedLSTM.BG = widenGate(lstm.WxG, lstm.WhG, lstm.BG)

	return widenBranch{
		trunk: &Params{
			Hidden: hidden,

			Encoders: cloneEncoders(trunk.Encoders),
			Wpi:      wpi, Bpi: cloneMatrix(trunk.Bpi),
			Wv: wv, Bv: cloneMatrix(trunk.Bv),
		},
		lstm: widenedLSTM,
	}
}
