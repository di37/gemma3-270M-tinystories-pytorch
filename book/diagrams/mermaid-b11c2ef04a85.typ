// Chapter 4: one pass of the pre-training loop in PreTrainer.train, for every
// micro-batch.
// Fletcher drawing of the Mermaid block in tutorial/04-pre-training.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#let decision(pos, body, name) = node(pos, body, name: name,
  shape: fletcher.shapes.diamond, fill: white, inset: 3pt)

// Column 0 is empty: the three arrows back to the next micro-batch run up it.
#brand-diagram(
  spacing: (18pt, 12pt),

  node((1, 0), [micro-batch number n], name: <a>),
  decision((1, 1), [n is a multiple \ of eval_iters?], <b>),
  node((2, 2), [evaluate train and val loss, \ save best_model_params.pt if better, \ mark a save as pending], name: <c>),
  node((1, 3), [get_batch, forward under autocast, \ loss divided by accumulation steps], name: <d>),
  node((1, 4), [backward: gradients add up in .grad], name: <e>),
  decision((1, 5), [last micro-batch of an \ accumulation window?], <f>),
  node((1, 6), [unscale, clip to 0.5, optimizer step, \ zero the gradients, scheduler step], name: <g>),
  decision((1, 7), [save pending?], <h>),
  node((1, 8), [write training_state.pt], name: <i>),

  edge(<a>, <b>, "-|>"),
  edge(<b>, (2, 1), <c>, "-|>", label: note[yes], label-side: left, label-pos: (0, 50%)),
  edge(<b>, <d>, "-|>", label: note[no], label-side: right),
  edge(<c>, (2, 3), <d>, "-|>"),
  edge(<d>, <e>, "-|>"),
  edge(<e>, <f>, "-|>"),
  edge(<f>, (0, 5), (0, 0), <a>, "-|>", label: note[no], label-side: right, label-pos: (0, 50%)),
  edge(<f>, <g>, "-|>", label: note[yes], label-side: left),
  edge(<g>, <h>, "-|>"),
  edge(<h>, <i>, "-|>", label: note[yes], label-side: left),
  edge(<h>, (0, 7), (0, 0), <a>, "-|>", label: note[no], label-side: right, label-pos: (0, 50%)),
  edge(<i>, (0, 8), (0, 0), <a>, "-|>"),
)
