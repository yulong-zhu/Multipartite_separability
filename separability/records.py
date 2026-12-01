"""Section III step (4), Appendix B1: explicit finite input records."""
import json
from pathlib import Path
import numpy as np


def save_record(path,model,params,p):
    """Store raw factors and positive weights, interpreted as exact binary64 inputs.

    Rounded exponentials define the saved weights. The verifier renormalizes them
    independently and never assumes exact equality to the training softmax.
    """
    path=Path(path)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite saved decomposition: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    logits=np.asarray(params['logits'],dtype=np.float64)
    arrays=dict(format_version='paper_v1',n=model.n,name=model.name,excitations=model.excitations,
        p=float(p),spec_json=json.dumps(model.spec),terms_per_partition=model.terms_per_partition,
        weights_rational=np.exp(logits-logits.max()),symmetry=model.symmetry)
    for i,pi in enumerate(params['factors']):
        for j,raw in enumerate(pi):
            arrays[f'factor_{i}_{j}']=np.asarray(raw,dtype=np.float64)
    np.savez_compressed(path,**arrays)
    return path


def save_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
