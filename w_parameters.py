"""Measured W/FSEP profiles for N=3..10, without saved decompositions as inputs.

Profiles are finite-study recommendations, never guarantees of global optimality.
The accompanying JSON contains only experiment settings and provenance. The
optimizer receives no historical lower bound or target certificate value.
"""
from copy import deepcopy
import json
from pathlib import Path


def recommended_w_config(n, profile='quality', *, seed=42, output='results'):
    """Return a normal run.py config, ready for explicit caller overrides.

    quality: best tested seed-42 search at residual_goal=1e-9, subsequently checked
    with two further master seeds. economy: fastest tested seed-42 search within
    0.01% of that lower bound. Timing/seed uncertainty is documented in the study.
    """
    if isinstance(n,bool) or not isinstance(n,int) or not 3<=n<=10:
        raise ValueError('Measured W-state profiles cover integer N=3..10 only')
    if profile not in ('quality','economy'):
        raise ValueError('profile must be quality or economy')
    path=Path(__file__).resolve().parent/'configs'/'w_recommended.json'
    data=json.loads(path.read_text(encoding='utf-8'))
    config=deepcopy(data['profiles'][str(n)][profile]['config'])
    if config['model']['state']!='W' or config['model']['structure']!='FSEP':
        raise ValueError('A W profile must refer to full separability')
    config['seed']=seed
    config['output']=str(output)
    return config
