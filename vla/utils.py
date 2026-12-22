from dataclasses import asdict, is_dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any


def timestamp_for_directory():
    return f"{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}"


def create_with_optional_args(root: str, args: Any = None) -> Path:
    dir = Path(root).joinpath(timestamp_for_directory())
    dir.mkdir(parents=True, exist_ok=True)
    if args is not None:
        with open(dir.joinpath("__args.json"), "w+") as f:
            json.dump(asdict(args) if is_dataclass(
                args) else vars(args), f, indent=2)
    return dir

