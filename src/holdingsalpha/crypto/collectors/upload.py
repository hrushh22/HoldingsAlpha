"""Push collected snapshots to a Hugging Face dataset repo.

Needs HF_TOKEN in the environment. The dataset is created private on first use because venue
terms on redistributing raw data have not been reviewed yet.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("data/crypto/raw"))
    parser.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", "hrushh22/holdingsalpha-crypto"))
    args = parser.parse_args(argv)

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN not set, skipping upload")
        return 0

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(args.src),
        repo_id=args.repo,
        repo_type="dataset",
        path_in_repo="raw",
        commit_message="Add snapshot",
    )
    print(f"uploaded {args.src} to {args.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
