"""Options shared by the workers in one evaluation process."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class RunSettings:
    spec_decode: str = "none"
    wiki_replay_dir: Optional[Path] = None

    @property
    def collaborative(self) -> bool:
        return self.spec_decode == "mareuse-d"


settings = RunSettings()
