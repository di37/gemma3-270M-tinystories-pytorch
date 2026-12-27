"""Looking inside trained checkpoints: sampling, perplexity and attention maps.

Used by the tools at the repository root, which work on the output of any stage from 02 on:

    sample.py               text from any checkpoint (raw prompt or the SFT instruction template)
    evaluate_checkpoint.py  seeded train / validation loss and perplexity on the token files
    visualize_attention.py  per-head attention heatmaps, local vs global layers, Q/K/V histograms

Modules:
    checkpoints: ``load_checkpoint`` recognises every checkpoint format the pipeline writes.
    cli: the arguments the three tools share.
    generation: prompts, seeded sampling and decoding.
    perplexity: ``evaluate_loss``, built on pre-training's ``LossEstimator``.
    attention: ``capture_attention``, per-head weights recomputed from forward-hook inputs.
    plots: matplotlib heatmaps and the local-vs-global comparison.

Nothing here changes the model code: attention is read through forward pre-hooks that are removed
again before ``capture_attention`` returns.
"""
