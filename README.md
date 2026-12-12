# Experiment — silent embodied J-space

Edit: Chat insta was taking shortcuts. Astra 6.3 is fixing them in Experiment4

![pic](picc.png)

A prototype, not a demonstrated result. Reuses buddy/brain.py, pack.py and qwen.py verbatim from LilBuddy6. The body is a new minimal perspective-rendered room, not SmartFly's oscillatory controller.

    pip install -r requirements.txt
    python experiment.py --smoke
    python experiment.py --samples 120 --steps 12

Use an existing torch CUDA installation on Windows. First real run downloads frozen VideoMAE, Qwen3-1.7B and the LilBuddy lens pack. CPU is supported but slow. No webcam, external actions or text generation.

1. Random forward/turn commands generate 16-frame clips.
2. A small inverse dynamics MLP learns commands from static view and observed VideoMAE feature changes. Reports held-out MSE against zero.
3. Match exact single-word Kinetics labels to LilBuddy lens words; estimate VideoMAE class gradients under common token perturbations. Fit a rank-limited partial isometry on 80% of anchors.
4. Compare held-out direction cosines and physical commands for real, shuffled and zero goals.
5. Close a silent loop using the existing layer-15 to layer-9 rotation, fixed neutral token carrier, and no generated text.

Outputs: results.json and room_real.png, room_shuffled.png, room_zero.png.

Limitations: synthetic clips are out of distribution; gradient directions are not necessarily attainable feature displacements. Inverse dynamics only learns sampled movements, not arbitrary concepts. A single shuffled control and seed are exploratory, not statistical evidence. Zero goal may yield nonzero learned motor bias. No collisions or object manipulation yet. No persistent Qwen state across steps beyond the sensory feedback. No claim of learned intention. The full model run has not been verified by the author. If anchor matching fails, inspect model labels and pack vocabulary rather than silently substituting text embeddings.
