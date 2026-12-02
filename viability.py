"""Summarize measured viability; no clinical or model-derived efficacy claims."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

def summarize(rows):
    groups=defaultdict(lambda: defaultdict(list))
    seen=set()
    for row in rows:
        keys=("compound_id","context","condition_id","source","cell_line","cell_type")
        if any(not row[k].strip() for k in keys):
            raise ValueError("Missing identifier or provenance")
        compound,context,condition,source,line,kind=(row[k].strip() for k in keys)
        value=float(row["relative_viability"])
        if kind not in {"malignant","nonmalignant"} or not math.isfinite(value) or value<0:
            raise ValueError("Invalid viability or cell type")
        key=(compound,context,condition,source,line)
        if key in seen:
            raise ValueError("Duplicate cell line: aggregate replicates upstream")
        seen.add(key)
        groups[(compound,context,condition,source)][kind].append(value)
    output=[]
    for (compound,context,condition,source),values in sorted(groups.items()):
        tumor=values["malignant"]
        normal=values["nonmalignant"]
        t=median(tumor) if tumor else None
        n=median(normal) if normal else None
        output.append({"compound_id":compound,"context":context,"condition_id":condition,"source":source,
            "malignant_n":len(tumor),"nonmalignant_n":len(normal),"malignant_median":t,"nonmalignant_median":n,
            "selectivity_difference":n-t if n is not None and t is not None else None,
            "status":"matched_descriptive_only" if tumor and normal else "missing_comparator"})
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    with open(a.input,newline="",encoding="utf-8") as f:
        result=summarize(csv.DictReader(f))
    if not result:
        raise ValueError("No measured observations")
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
