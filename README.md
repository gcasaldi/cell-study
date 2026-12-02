# Cell-Study — computational oncology research

Research goal: identify reproducible hypotheses for selective inhibition of malignant cells, preserving nonmalignant cells. Research only; not a medical device, treatment recommendation, or evidence of a cure.

## Initial milestone (2026-12-02)
- Google CellGemma E4B adapter: download the actual weights, predict residual gene expression, and reconstruct expression with the matching decoder.
- Independent experimental viability evidence: summarize harmonized public screening results separately from model output.
- No biological experiment or model inference has yet been completed by this project.

## Run
Python 3.11+; for inference use a suitable CUDA GPU (Google documents approximately 18 GB VRAM at BF16), internet access and any applicable Hugging Face access requirements. Use a clean virtual environment.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python cellgemma_screen.py --candidates candidates.csv --revision MODEL_COMMIT_SHA --output predictions.json
python viability.py --input viability.csv --output evidence.json
```

Replace MODEL_COMMIT_SHA with the actual immutable model revision from the Hugging Face repository. Candidate CSV columns: drug,smiles,concentration_um. Concentrations are assay metadata only, not human dosing. Use verified compound identifiers, matched experimental concentrations and public research data. The initial adapter uses the model's bundled Tahoe control samples, and is a technical pilot, not a held-out efficacy benchmark. Default cell index is 0; pass --cell-index as needed. Output includes gene-level changes and sampling metadata, not predicted viability. Inspect any truncated outputs before use.

Viability CSV columns: compound_id,context,cell_line,cell_type,condition_id,relative_viability,source. Cell type must be malignant or nonmalignant; values are measured relative to vehicle control (1 = control). Context and condition_id must match between malignant/nonmalignant groups (tissue, assay, exposure and concentration). Aggregate technical replicates upstream with documented methodology. Do not mix assay scales or doses. Missing matched controls are explicitly marked. The script does not use or merge CellGemma predictions as measured evidence.

## Scientific milestones
1. Technical replication of the official model example and baseline.
2. Select a single cancer subtype using documented dataset coverage; match cell lines, nonmalignant comparators and assay metadata.
3. Benchmark transcriptional predictions on genuinely independent held-out measurements; document potential training overlap, batch effects, random seeds, baseline comparisons and uncertainty.
4. Compare with independent viability screens; assess selectivity, toxicity, resistance and reproducibility. Do not infer death from transcription alone.
5. Seek qualified oncology collaboration for independent validation. No clinical claims without appropriate preclinical and clinical evidence.

## Primary sources
- https://deepmind.google/models/gemma/cellgemma/
- https://huggingface.co/google/cellgemma-e4b
- https://gemma.ai/models/cellgemma/inference/
- https://depmap.org/repurposing/
- https://www.nature.com/articles/s43018-019-0018-6

Data and models retain their original terms. No personal patient data or proprietary datasets in this public repository. Do not commit credentials, raw datasets or model weights.
