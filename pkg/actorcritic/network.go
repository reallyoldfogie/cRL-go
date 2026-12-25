package actorcritic

import (
	"github.com/reallyoldfogie/cRL-go/pkg/autograd"
	"github.com/reallyoldfogie/cRL-go/pkg/mat"
)

// layerVars wraps one hidden Layer's matrices as autograd.Var leaves.
type layerVars struct {
	W, B *autograd.Var
}

// paramVars wraps a Params' hidden layers and both heads as
// autograd.Var leaves.
type paramVars struct {
	Hidden   []layerVars
	Wpi, Bpi *autograd.Var
	Wv, Bv   *autograd.Var

	// Encoders are the slot encoders' vars (nil without encoders).
	Encoders []encoderVars
}

func (p paramVars) all() []*autograd.Var {
	vars := make([]*autograd.Var, 0, len(p.Hidden)*2+4)
	for _, l := range p.Hidden {
		vars = append(vars, l.W, l.B)
	}
	vars = append(vars, p.Wpi, p.Bpi, p.Wv, p.Bv)
	for _, e := range p.Encoders {
		vars = append(vars, e.all()...)
	}
	return vars
}

// chain mirrors pkg/policy/network.go's sticky-error op-chaining helper.
// It's duplicated here, rather than shared, so this package has no
// dependency on pkg/policy's unexported internals — see this package's
// doc comment for why pkg/policy and pkg/actorcritic are kept separate.
type chain struct{ err error }

func (c *chain) matMul(a, b *autograd.Var) *autograd.Var {
	if c.err != nil {
		return nil
	}
	v, err := autograd.MatMul(a, b)
	c.err = err
	return v
}

func (c *chain) add(a, b *autograd.Var) *autograd.Var {
	if c.err != nil {
		return nil
	}
	v, err := autograd.Add(a, b)
	c.err = err
	return v
}

func (c *chain) relu(a *autograd.Var) *autograd.Var {
	if c.err != nil {
		return nil
	}
	v, err := autograd.ReLU(a)
	c.err = err
	return v
}

func (c *chain) softmax(a *autograd.Var) *autograd.Var {
	if c.err != nil {
		return nil
	}
	v, err := autograd.Softmax(a)
	c.err = err
	return v
}

// buildForward wires up the shared trunk (input -> Hidden[0] -> ReLU ->
// ... -> Hidden[n-1] -> ReLU) and both heads (Wpi,Bpi -> Softmax for
// the policy output; Wv,Bv for the value output), returning both
// output Vars.
// policyMaskBias, when non-nil, is added to the policy head's
// pre-softmax logits before Softmax — see
// TrainingNetwork.MaskBias's doc comment for why; it never touches the
// value head.
func buildForward(input *autograd.Var, p paramVars, policyMaskBias *autograd.Var) (policyOutput, valueOutput *autograd.Var, err error) {
	c := &chain{}

	a := c.encodeInput(input, p.Encoders)
	for _, layer := range p.Hidden {
		z := c.matMul(layer.W, a)
		zb := c.add(z, layer.B)
		a = c.relu(zb)
	}

	zpi := c.matMul(p.Wpi, a)
	zpib := c.add(zpi, p.Bpi)
	policyLogits := zpib
	if policyMaskBias != nil {
		policyLogits = c.add(zpib, policyMaskBias)
	}
	policyOutput = c.softmax(policyLogits)

	zv := c.matMul(p.Wv, a)
	valueOutput = c.add(zv, p.Bv)

	return policyOutput, valueOutput, c.err
}

// buildParamVars wraps params' hidden layers and both heads as
// autograd.Var leaves, using wrap (autograd.Constant for a read-only
// InferenceNetwork, autograd.Parameter for a gradient-accumulating
// TrainingNetwork) for every matrix.
func buildParamVars(params *Params, wrap func(*mat.Matrix) *autograd.Var) paramVars {
	hidden := make([]layerVars, len(params.Hidden))
	for i, layer := range params.Hidden {
		hidden[i] = layerVars{W: wrap(layer.W), B: wrap(layer.B)}
	}

	return paramVars{
		Hidden: hidden,
		Wpi:    wrap(params.Wpi),
		Bpi:    wrap(params.Bpi),
		Wv:     wrap(params.Wv),
		Bv:     wrap(params.Bv),

		Encoders: buildEncoderVars(params.Encoders, wrap),
	}
}

// InferenceNetwork is a forward-only computation graph over a shared,
// read-only Params (its weight/bias Vars alias Params' matrices via
// autograd.Constant, exactly as pkg/policy.InferenceNetwork does, for
// the same reason: many goroutines can build one InferenceNetwork each
// and run forward passes concurrently against the same frozen weights).
// Its Graph is built with autograd.BuildGraphMulti over both outputs, so
// a single Forward call computes the policy distribution and the value
// estimate together without recomputing the shared trunk twice.
type InferenceNetwork struct {
	Input        *autograd.Var
	PolicyOutput *autograd.Var
	ValueOutput  *autograd.Var
	Graph        *autograd.Graph
}

// NewInferenceNetwork builds an InferenceNetwork over params.
func NewInferenceNetwork(params *Params) (*InferenceNetwork, error) {
	input := autograd.NewVar(params.InputSize(), 1, autograd.FlagNone)

	pv := buildParamVars(params, autograd.Constant)

	policyOutput, valueOutput, err := buildForward(input, pv, nil)
	if err != nil {
		return nil, err
	}

	return &InferenceNetwork{
		Input:        input,
		PolicyOutput: policyOutput,
		ValueOutput:  valueOutput,
		Graph:        autograd.BuildGraphMulti(policyOutput, valueOutput),
	}, nil
}

// TrainingNetwork wraps a Params' hidden layers and both heads as
// gradient-accumulating (autograd.Parameter) leaves feeding the same
// shared trunk built by buildForward, exposing both PolicyOutput and
// ValueOutput so a loss can be composed from them.
//
// Unlike pkg/policy.TrainingNetwork, TrainingNetwork does not build a
// Graph or own a Loss: the actual PPO objective (combining
// PolicyOutput, ValueOutput, an advantage signal, an old
// action-log-probability, and a value target) depends on rollout data
// this package doesn't produce, so it's composed on top of this network
// by its trainer instead. ZeroGrad and ApplyGradientStep only touch
// parameter Grad/Val buffers directly, so they work regardless of what
// loss graph a caller builds on top of PolicyOutput/ValueOutput.
type TrainingNetwork struct {
	Input        *autograd.Var
	PolicyOutput *autograd.Var
	ValueOutput  *autograd.Var
	// MaskBias is added to PolicyOutput's pre-softmax logits every
	// Forward call: 0 for a legal action, maskedActionLogitBias for an
	// illegal one (see SetActionMask). Masking here, rather than by
	// renormalizing PolicyOutput after Softmax, means PolicyOutput stays
	// "the distribution the sampled action actually came from" for any
	// mask, so a loss built on top of it (e.g. pkg/ppo's) needs no
	// mask-specific changes to stay correct — see
	// docs/plans/19-training-time-action-masking.md.
	MaskBias *autograd.Var

	params paramVars
}

// NewTrainingNetwork builds a TrainingNetwork over params.
func NewTrainingNetwork(params *Params) (*TrainingNetwork, error) {
	input := autograd.NewVar(params.InputSize(), 1, autograd.FlagNone)

	pv := buildParamVars(params, autograd.Parameter)

	maskBias := autograd.NewVar(params.OutputSize(), 1, autograd.FlagNone)
	policyOutput, valueOutput, err := buildForward(input, pv, maskBias)
	if err != nil {
		return nil, err
	}

	return &TrainingNetwork{
		Input:        input,
		PolicyOutput: policyOutput,
		ValueOutput:  valueOutput,
		MaskBias:     maskBias,
		params:       pv,
	}, nil
}

// maskedActionLogitBias mirrors pkg/policy.TrainingNetwork's constant of
// the same name and purpose; see SetActionMask.
const maskedActionLogitBias float32 = -1e9

// SetActionMask overwrites MaskBias ahead of one Forward/Backward call:
// 0 for a legal action, maskedActionLogitBias for an illegal one. A nil
// mask (or one with every entry true) clears MaskBias entirely,
// reproducing the network's unmasked behavior exactly.
func (n *TrainingNetwork) SetActionMask(mask []bool) {
	n.MaskBias.Val.Clear()
	for i, allowed := range mask {
		if !allowed {
			n.MaskBias.Val.Data[i] = maskedActionLogitBias
		}
	}
}

// Parameters returns every one of the network's trainable weight and
// bias Vars (the same set ZeroGrad and ApplyGradientStep iterate
// internally), so external callers — gradient-checking a loss built on
// top of this network (see pkg/ppo), or a future per-parameter optimizer
// — can access them without reaching into unexported fields.
func (n *TrainingNetwork) Parameters() []*autograd.Var {
	return n.params.all()
}

// ZeroGrad clears every parameter's accumulated gradient. Call this once
// per training batch, after applying the previous batch's gradient step.
func (n *TrainingNetwork) ZeroGrad() {
	for _, p := range n.params.all() {
		p.Grad.Clear()
	}
}

// ApplyGradientStep performs one manual (vanilla) SGD step, identical in
// shape to pkg/policy.TrainingNetwork.ApplyGradientStep:
// param -= learningRate/sampleCount * accumulatedGradient, for every
// parameter. If sampleCount is 0, no update is applied.
func (n *TrainingNetwork) ApplyGradientStep(learningRate float32, sampleCount int) {
	if sampleCount == 0 {
		return
	}

	scale := learningRate / float32(sampleCount)
	for _, p := range n.params.all() {
		p.Grad.Scale(scale)
		_ = p.Val.Sub(p.Val, p.Grad)
	}
}
