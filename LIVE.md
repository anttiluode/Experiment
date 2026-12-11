# Live explorer

Keep the original experiment intact. Install its requirements, then create a photos directory with at least four real JPG or PNG object photographs (8–12 recommended). Use your own photos; filenames are never passed to Qwen. No automatic photo download.

    python live.py --samples 240

Open http://127.0.0.1:7861 after training and calibration. The page shows the eye, trail, latest commentary and the exact view at commentary time. Real, shuffled, blind and zero modes, fatigue, pause and text nudge are available. Clear the nudge field and send to remove it.

The body learns visual changes from random movements before Qwen is loaded. It scores seven predicted achievable changes. DeiT class gradients are averaged across up to eight photos; held-out anchor cosine and forward prediction MSE are displayed. Qwen uses a multi-token carrier and first-slot injection. The blind mode removes incoming Qwen vision but retains outgoing rotation and the body's local visual fatigue; set fatigue to zero for a cleaner optic-nerve comparison. Zero mode waits. The local server binds only to loopback.

The loop is cooperative: commentary generation temporarily pauses movement, but the web page remains responsive. No guaranteed frame rate. Commentary is replaced at each thought, not streamed token by token. The live log appends to live_log.jsonl. Switches are exploratory, not matched trials. Gradient-to-activation correspondence remains an open hypothesis; neither commentary nor motion is proof of semantic transfer. No desk or persistent thought recurrence yet. Full CUDA execution not tested.