// Chapter 6: how a KV cache turns generation into one prefill and many
// one-token steps.
// Fletcher drawing of the Mermaid block in tutorial/06-kv-cache.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

// Column 3 is empty: the decode loop runs back up it to the layers.
#brand-diagram(
  spacing: (12pt, 12pt),

  node((1, 0), [Prompt ids, shape (B, T)], name: <a>),
  node((1, 1), [model.new_cache: one empty cache per layer], name: <b>),
  node((1, 2), [Prefill: forward_step(prompt, cache)], name: <c>),
  node((1, 3), [Each layer: project q, k, v, \ apply QK-norm, rotate q and k \ by RoPE at their absolute position], name: <d>),
  node((1, 4), [Append k and v (1 key/value head) \ to this layer's cache], name: <e>),
  node((0, 5), [Sliding layer: \ RollingKVCache keeps the \ last sliding_window entries], name: <f>),
  node((2, 5), [Global layer: KVCache \ keeps every entry], name: <g>),
  node((1, 6), [New queries attend to the \ cached keys and values], name: <h>),
  node((1, 7), [Logits of the last position, \ then sample_next picks a token], name: <i>),
  node((1, 8), [Decode: forward_step(new token, cache), \ one token per step], name: <j>),

  edge(<a>, <b>, "-|>"),
  edge(<b>, <c>, "-|>"),
  edge(<c>, <d>, "-|>"),
  edge(<d>, <e>, "-|>"),
  edge(<e>, <f>, "-|>"),
  edge(<e>, <g>, "-|>"),
  edge(<f>, <h>, "-|>"),
  edge(<g>, <h>, "-|>"),
  edge(<h>, <i>, "-|>"),
  edge(<i>, <j>, "-|>"),
  edge(<j>, (3, 8), (3, 3), <d>, "-|>"),
)
