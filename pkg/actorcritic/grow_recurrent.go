package actorcritic

import (
	"fmt"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/mat"
)

// GrowRecurrentInputSize returns a new RecurrentParams whose input size
// is rp's own plus addCols, computing an IDENTICAL function to rp on any
// input whose addCols new trailing components are all zero — not an
// approximation, exactly identical, because the new columns always
// multiply an always-zero input regardless of their own value; they are
// filled with zero only for cleanliness, never because the value
// matters. rp itself is unmodified.
//
// Built for hierarchical.GrowRecurrentSubgoals: a sub-policy's
// observation is the environment's own observation with a subgoal
// one-hot block appended, always at the end and always sized to
// Config.NumSubgoals (see hierarchical's own augmentObservation).
// Growing that count only ever appends new trailing zero slots after an
// existing subgoal's own one-hot bit — it never moves — so every
// existing sub-policy's Hidden[0] input layer just needs addCols new
// columns to match, and since this specific sub-policy's own one-hot
// bit is never anywhere in those new trailing positions, those columns
// are multiplied by zero on literally every forward pass this exact
// network will ever see again, not merely on past data.
//
// Both PolicyTrunk and ValueTrunk are widened the same way, since both
// branches consume the same augmented observation. Neither LSTM is
// touched: both consume HiddenSize-wide trunk output, independent of
// input width.
//
// addCols must be positive.
func GrowRecurrentInputSize(rp *RecurrentParams, addCols int) (*RecurrentParams, error) {
	rp.mu.RLock()
	defer rp.mu.RUnlock()

	if addCols <= 0 {
		return nil, fmt.Errorf("actorcritic: GrowRecurrentInputSize: addCols must be positive, got %d", addCols)
	}

	policy := growTrunkInputSize(rp.policyTrunk(), addCols)
	value := growTrunkInputSize(rp.valueTrunk(), addCols)
	policyLSTM := rp.policyLSTM().clone()
	valueLSTM := rp.valueLSTM().clone()

	return &RecurrentParams{
		Trunk: policy, LSTM: policyLSTM,
		PolicyTrunk: policy, ValueTrunk: value,
		PolicyLSTM: policyLSTM, ValueLSTM: valueLSTM,
	}, nil
}

// growTrunkInputSize returns a new Params computing the same function as
// p for any input whose addCols new trailing components are zero: only
// Hidden[0].W gets addCols new, zero-valued columns (its input is the
// thing growing); every other layer and both heads are deep copies,
// unchanged in shape and value.
func growTrunkInputSize(p *Params, addCols int) *Params {
	hidden := make([]Layer, len(p.Hidden))
	hidden[0] = Layer{W: p.Hidden[0].W.WithExtraColumns(addCols), B: cloneMatrix(p.Hidden[0].B)}
	for i := 1; i < len(p.Hidden); i++ {
		hidden[i] = Layer{W: cloneMatrix(p.Hidden[i].W), B: cloneMatrix(p.Hidden[i].B)}
	}
	return &Params{
		Hidden: hidden,

		Encoders: cloneEncoders(p.Encoders),
		Wpi:      cloneMatrix(p.Wpi), Bpi: cloneMatrix(p.Bpi),
		Wv: cloneMatrix(p.Wv), Bv: cloneMatrix(p.Bv),
	}
}

// GrowRecurrentPolicyHead returns a new RecurrentParams whose policy
// output width is rp's own plus addOutputs, leaving every existing
// category's own logit computation completely unchanged — not an
// approximation for the OLD categories' logits: a linear head's row i
// depends only on row i's own weights and the shared hidden input,
// never on any other row (see Params' own forward-pass diagram), and
// neither the trunk nor the hidden input it feeds from is touched
// either. The combined softmax's normalization does shift once the new
// categories carry any probability mass at all — that is an unavoidable
// property of adding real choices to a categorical distribution, not
// something this function (or any choice of init scale) can avoid, so
// do not expect identical post-softmax probabilities for the old
// categories, only identical logits/weights.
//
// New rows are Xavier-scale random (the same bound NewParams' own Wpi
// uses for a head this size), not zero: PPO's entropy bonus needs some
// initial sampling probability on a new category to ever discover it
// through rollouts at all — a too-cold start risks the meta-controller
// effectively never trying it. See
// docs/plans/37-hierarchical-rl-task-autonomy.md (mc-rsi-trainer) for
// the fuller tradeoff this is one side of.
//
// The value head (Wv/Bv), the trunks' Hidden layers, and both LSTMs are
// all untouched. ValueTrunk.Wpi/Bpi do grow too, exactly like
// PolicyTrunk's own — not because anything ever reads the value
// branch's own policy head (nothing does: the value branch's Wv/Bv is
// its only meaningful output), but because RecurrentParams'
// checkpoint format stores a single OutputSize for both branches
// together (see toRecurrentNetworkData/fromRecurrentNetworkData) and
// requires both trunks' Wpi to agree in shape to round-trip at all —
// an invariant NewRecurrentParams already keeps by construction, so
// growth has to keep it too. Both grow with independently-drawn random
// rows; their actual values never matter.
//
// Built only for the meta-controller side of
// hierarchical.GrowRecurrentSubgoals: a sub-policy's own OutputSize (the
// environment's fixed action space) never changes when NumSubgoals
// does, so nothing calls this for a sub-policy.
//
// addOutputs must be positive.
func GrowRecurrentPolicyHead(rp *RecurrentParams, addOutputs int, rng *rand.Rand) (*RecurrentParams, error) {
	rp.mu.RLock()
	defer rp.mu.RUnlock()

	if addOutputs <= 0 {
		return nil, fmt.Errorf("actorcritic: GrowRecurrentPolicyHead: addOutputs must be positive, got %d", addOutputs)
	}

	policy := growPolicyHeadRows(rp.policyTrunk(), addOutputs, rng)
	value := growPolicyHeadRows(rp.valueTrunk(), addOutputs, rng)
	policyLSTM := rp.policyLSTM().clone()
	valueLSTM := rp.valueLSTM().clone()

	return &RecurrentParams{
		Trunk: policy, LSTM: policyLSTM,
		PolicyTrunk: policy, ValueTrunk: value,
		PolicyLSTM: policyLSTM, ValueLSTM: valueLSTM,
	}, nil
}

// growPolicyHeadRows returns a new Params with addOutputs new rows
// appended to Wpi/Bpi (row-major storage means this is a plain append to
// the end of Data, unlike growTrunkInputSize's column growth — see
// mat.Matrix.WithExtraColumns' own doc comment for that contrast) and
// every other field a deep copy, unchanged in shape and value.
func growPolicyHeadRows(p *Params, addOutputs int, rng *rand.Rand) *Params {
	hiddenSize := p.HiddenSize()
	bound := xavierBound(hiddenSize, p.OutputSize()+addOutputs)

	newRows := mat.New(addOutputs, hiddenSize)
	newRows.FillRand(rng, -bound, bound)
	wpi := &mat.Matrix{
		Rows: p.Wpi.Rows + addOutputs,
		Cols: p.Wpi.Cols,
		Data: append(append([]float32{}, p.Wpi.Data...), newRows.Data...),
	}
	bpi := &mat.Matrix{
		Rows: p.Bpi.Rows + addOutputs,
		Cols: 1,
		Data: append(append([]float32{}, p.Bpi.Data...), make([]float32, addOutputs)...),
	}

	hidden := make([]Layer, len(p.Hidden))
	for i, layer := range p.Hidden {
		hidden[i] = Layer{W: cloneMatrix(layer.W), B: cloneMatrix(layer.B)}
	}

	return &Params{
		Hidden: hidden,

		Encoders: cloneEncoders(p.Encoders),
		Wpi:      wpi, Bpi: bpi,
		Wv: cloneMatrix(p.Wv), Bv: cloneMatrix(p.Bv),
	}
}
