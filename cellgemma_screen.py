"""Research-only CellGemma pilot using official Tahoe sample controls."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

MODEL_ID = "google/cellgemma-e4b"
# Fixed instruction specified by Google: https://gemma.ai/models/cellgemma/inference/
PREAMBLE = ("Examine how the single-cell sample, captured in 'Source:', responds"
            " transcriptionally to the perturbation under the stated experimental"
            " conditions. You are given the dataset-wide average prediction in 'Mean"
            " Global prediction:' and you need to predict the residual from that mean"
            " to the true final expression.")

def ranked_sentence(genes, values):
    return " ".join(g for g, v in sorted(zip(genes, values), key=lambda x: -x[1])[:1000] if v > 0)

def parse_residual(raw, genes):
    valid = set(genes)
    up, down, seen = [], [], set()
    for token in raw.split():
        if len(token) < 2 or token[0] not in "+-":
            continue
        gene = token[1:].upper()
        if gene in valid and gene not in seen:
            (up if token[0] == "+" else down).append(gene)
            seen.add(gene)
    return up, down

def read_candidates(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No candidates")
    for row in rows:
        for key in ("drug", "smiles"):
            if not row[key].strip() or "\n" in row[key] or "\r" in row[key]:
                raise ValueError("Invalid metadata: " + key)
        dose = float(row["concentration_um"])
        if not math.isfinite(dose) or dose <= 0:
            raise ValueError("Invalid assay concentration")
    return rows

def run(args):
    import numpy as np
    import torch
    import safetensors.torch
    from torch import nn
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not re.fullmatch(r"[a-fA-F0-9]{40}", args.revision):
        raise ValueError("Supply the immutable 40-character HF model commit SHA")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this BF16 pilot")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable GPU is required")
    if args.cell_index < 0 or args.max_tokens < 1:
        raise ValueError("Invalid cell index or token limit")
    candidates = read_candidates(args.candidates)
    set_seed(args.seed)
    def download(name):
        return hf_hub_download(MODEL_ID, name, revision=args.revision)
    def read(name):
        return json.loads(Path(download(name)).read_text(encoding="utf-8"))
    data = read("controls_sample.json")["tahoe"]
    genes = [g.upper() for g in data["genes"]]
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate genes")
    control = np.asarray(data["cells"][args.cell_index]["expression"], dtype=np.float32)
    means = {k.upper(): v for k,v in read("decoders/tahoe/mean_delta_global.json").items()}
    baseline = np.maximum(0, control + np.asarray([means[g] for g in genes], dtype=np.float32))
    if len(control) != len(genes) or not np.isfinite(baseline).all():
        raise ValueError("Invalid expression input")

    class Decoder(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            d = cfg["input_dim"] + 1
            self.bn0 = nn.BatchNorm1d(d)
            layers = [self.bn0]
            for h in cfg["hidden_dims"]:
                layers.extend([nn.Linear(d,h),nn.ReLU()])
                d = h
            self.mlp = nn.Sequential(*layers,nn.Linear(d,1))
        def forward(self, features, expr):
            ctrl = expr.reshape(-1,1)
            x = self.mlp(torch.cat([features,ctrl],dim=1))
            eps = 1e-6
            safe = ctrl - torch.where(x >= 0, eps, -eps)
            neg = safe * torch.expm1((x/safe).clamp(max=88))
            return torch.where(x > 0,x,neg)+eps

    decoder = Decoder(read("decoders/tahoe/config.json")).eval()
    decoder.load_state_dict(safetensors.torch.load_file(download("decoders/tahoe/model.safetensors")))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=args.revision, device_map="auto", dtype=torch.bfloat16).eval()
    index = {g:i for i,g in enumerate(genes)}
    results = []
    for row in candidates:
        meta = f'Drug name: {row["drug"]}\nDrug SMILES: {row["smiles"]}\nConcentration: {float(row["concentration_um"])} uM'
        prompt = f"{PREAMBLE}\n\n{meta}\n\nSource: {ranked_sentence(genes,control)}\n\nMean Global prediction: {ranked_sentence(genes,baseline)}\nTarget: "
        inputs = tokenizer(f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=True, temperature=0.7,
                                 pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=[tokenizer.eos_token_id,tokenizer.convert_tokens_to_ids("<turn|>")])
        generated = ids[0,inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(generated,skip_special_tokens=True).strip()
        up,down = parse_residual(raw,genes)
        residual = np.zeros_like(baseline)
        features,indices = [],[]
        for direction, group in ((1.0,up),(0.0,down)):
            for rank,gene in enumerate(group):
                features.append([direction,float(rank),float(len(up)),float(len(down))]+[0.0]*7+[1.0])
                indices.append(index[gene])
        if indices:
            with torch.no_grad():
                residual[indices] = decoder(torch.tensor(features,dtype=torch.float32),torch.tensor(baseline[indices])).numpy().flatten()
        pred = baseline+residual
        lfc = pred-control
        if not np.isfinite(lfc).all():
            raise ValueError("Nonfinite prediction")
        results.append({"candidate":row,"raw_residual":raw,"up":up,"down":down,
                        "potentially_truncated":len(generated)>=args.max_tokens,
                        "empty_residual":not indices,"predicted_expression":pred.tolist(),
                        "predicted_log_expression_change":lfc.tolist()})
    Path(args.output).write_text(json.dumps({"evidence":"in_silico_only","model":MODEL_ID,"revision":args.revision,
        "dataset":"tahoe","cell_index":args.cell_index,"seed":args.seed,"max_tokens":args.max_tokens,
        "temperature":0.7,"genes":genes,"results":results},indent=2,allow_nan=False),encoding="utf-8")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates",required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--cell-index",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-tokens",type=int,default=8192)
    run(p.parse_args())
