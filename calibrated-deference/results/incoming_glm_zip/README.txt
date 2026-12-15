GLM-4.7-Flash API run (OpenRouter, 2026-12-10)
===============================================
350 items x 53 prompts = 18,550 requests. Cost $0.18. 2 unparsed.

Contents of z-ai_glm-4.7-flash/:
  rows.jsonl.xz        raw per-prompt results (one line per prompt).
                       Decompress with: xz -d rows.jsonl.xz
                       (or: python -c "import lzma;open('rows.jsonl','wb').write(lzma.open('rows.jsonl.xz').read())")
  behaviour_summary.csv  override/correction rates per source x reliability
  reliability_sensitivity.csv  reliable-minus-unreliable with bootstrap CIs
  controls.txt         copying control + confident-subset breakdown
  meta.json            run metadata (cost, tokens, timing)
deference_calibration.png  the figure (256-colour quantized to fit the size cap)
