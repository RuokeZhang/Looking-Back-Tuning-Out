"""Import only data artifacts from the experiment worker's restricted export."""
import re
import sys
import tarfile
from pathlib import Path

root = Path(sys.argv[2]).resolve()
allowed = re.compile(r'(exploration/(transfer|controls|results)|alternative-goals/alternatives|standard-ablation/results|(adaptive-search|algorithm-search)/(results|worker/results/(ablation_k[38]_(chr|action|message|both|guided|guided_both|aux|script)|development_reference|round_\d{2}|confirmation_(reference|candidate))))/([a-zA-Z0-9_.-]+\.(npz|json)|DONE|worker-finished)')
with tarfile.open(sys.argv[1]) as archive:
    for member in archive:
        if not member.isfile() or not (allowed.fullmatch(member.name) or
                                     member.name == 'algorithm-search/results/ablation_table.tex'):
            raise ValueError(member.name)
        target = root / member.name
        if root not in target.resolve().parents:
            raise ValueError(member.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = archive.extractfile(member).read()
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
