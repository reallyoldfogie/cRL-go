package onnxexport

import (
	"fmt"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/mat"
	onnxpb "github.com/reallyoldfogie/cRL-go/pkg/onnx"
)

// appendEncodedInput emits trunk's slot encoders (actorcritic
// slot_encoder.go) in front of its first hidden layer and returns the
// name of the resulting trunk input - ObservationInputName itself when
// trunk has no encoders. The graph mirrors actorcritic's encodeInput for
// a batch of one: each group's records are sliced out of the [1, N]
// observation, reshaped to [Count, SlotWidth] (one row per slot), run
// through the shared two-layer MLP with Gemm, masked by their presence
// column, then pooled (ReduceSum + ReduceMax over rows) or flattened
// back to [1, Count*OutSize]; the encoded parts come first, followed by
// the plain observation features in order.
func appendEncodedInput(nodes []*onnxpb.NodeProto, initializers []*onnxpb.TensorProto, prefix string, trunk *actorcritic.Params) ([]*onnxpb.NodeProto, []*onnxpb.TensorProto, string) {
	if len(trunk.Encoders) == 0 {
		return nodes, initializers, ObservationInputName
	}
	name := func(format string, args ...any) string { return prefix + fmt.Sprintf(format, args...) }
	slice := func(out, input string, axis, start, end int) {
		initializers = append(initializers,
			int64Tensor(out+".starts", int64(start)),
			int64Tensor(out+".ends", int64(end)),
			int64Tensor(out+".axes", int64(axis)),
		)
		nodes = append(nodes, opNode("Slice", out+".slice", []string{input, out + ".starts", out + ".ends", out + ".axes"}, out))
	}

	var parts, flat []string
	pos := 0
	for ei, e := range trunk.Encoders {
		b := e.Block
		if b.Offset > pos {
			out := name("enc%d.flat_before", ei)
			slice(out, ObservationInputName, 1, pos, b.Offset)
			flat = append(flat, out)
		}
		w1, w2, b2 := name("enc%d.w1", ei), name("enc%d.w2", ei), name("enc%d.b2", ei)
		initializers = append(initializers, matrixTensor(w1, e.W1), matrixTensor(w2, e.W2), biasTensor(b2, e.B2))
		for gi, g := range b.Groups {
			p := name("enc%d.g%d", ei, gi)
			// B1 + this group's bias, folded into one Gemm bias.
			bias := mat.New(b.HiddenSize, 1)
			_ = bias.Add(e.B1, e.GroupBias[gi])
			initializers = append(initializers, biasTensor(p+".b1", bias))

			slice(p+".records", ObservationInputName, 1, b.Offset+g.Start*b.SlotWidth, b.Offset+(g.Start+g.Count)*b.SlotWidth)
			initializers = append(initializers, int64Tensor(p+".rows_shape", int64(g.Count), int64(b.SlotWidth)))
			nodes = append(nodes,
				opNode("Reshape", p+".rows.reshape", []string{p + ".records", p + ".rows_shape"}, p+".rows"),
				gemmNode(p+".h1.gemm", p+".rows", w1, p+".b1", p+".h1.pre"),
				reluNode(p+".h1.relu", p+".h1.pre", p+".h1"),
				gemmNode(p+".h2.gemm", p+".h1", w2, b2, p+".h2.pre"),
				reluNode(p+".h2.relu", p+".h2.pre", p+".h2"),
			)
			slice(p+".presence", p+".rows", 1, 0, 1)
			nodes = append(nodes, mulNode(p+".masked.mul", p+".h2", p+".presence", p+".masked"))
			if g.Pool == actorcritic.SlotPoolConcat {
				initializers = append(initializers, int64Tensor(p+".flat_shape", 1, int64(g.Count*b.OutSize)))
				nodes = append(nodes, opNode("Reshape", p+".out.reshape", []string{p + ".masked", p + ".flat_shape"}, p+".out"))
				parts = append(parts, p+".out")
				continue
			}
			initializers = append(initializers, int64Tensor(p+".axes0", 0))
			nodes = append(nodes,
				opNode("ReduceSum", p+".sum.reduce", []string{p + ".masked", p + ".axes0"}, p+".sum", intAttr("keepdims", 1)),
				opNode("ReduceMax", p+".max.reduce", []string{p + ".masked", p + ".axes0"}, p+".max", intAttr("keepdims", 1)),
			)
			parts = append(parts, p+".sum", p+".max")
		}
		pos = b.Offset + b.NumSlots*b.SlotWidth
	}
	if n := trunk.InputSize(); pos < n {
		out := name("enc.flat_after")
		slice(out, ObservationInputName, 1, pos, n)
		flat = append(flat, out)
	}
	out := name("trunk_input")
	nodes = append(nodes, opNode("Concat", out+".concat", append(parts, flat...), out, intAttr("axis", 1)))
	return nodes, initializers, out
}
