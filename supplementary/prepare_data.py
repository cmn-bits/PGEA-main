"""Fetch the three evaluation splits or verify local files offline."""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supplementary.run_attack import DATA

DIGESTS = {
    "sst2": "fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529",
    "ag_news": "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
    "strategyQA": "d45b64bac89eea93147731ba4d757459e2d1cb8d7e6e73c59c6501e4e0a0dc61",
}


def verify(path, task):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != DIGESTS[task]:
        raise ValueError(f"{task} split differs from reference. Got SHA-256 {actual} for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Do not access the network")
    parser.add_argument("--task", choices=DATA, help="Only prepare this split")
    args = parser.parse_args()
    for task in ([args.task] if args.task else DATA):
        path = ROOT / DATA[task][0]
        if not path.is_file():
            if args.check:
                parser.error(f"Missing {path}")
            from huggingface_hub import hf_hub_download
            owner, dataset, filename = path.relative_to(ROOT / "datasets").as_posix().split("/", 2)
            cached = Path(hf_hub_download(repo_id=f"{owner}/{dataset}", repo_type="dataset",
                                          filename=filename))
            verify(cached, task)
            path.parent.mkdir(parents=True, exist_ok=True)
            with cached.open("rb") as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
        verify(path, task)
        print(f"OK  {task}  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
