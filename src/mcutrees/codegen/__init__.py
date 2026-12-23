"""IR -> C. Knows nothing about how the forest was trained."""

from dataclasses import dataclass
from pathlib import Path

import jinja2

from ..ir import Forest
from .kernels import KERNELS

TEMPLATES = jinja2.Environment(loader=jinja2.FileSystemLoader(Path(__file__).parent), trim_blocks=True, lstrip_blocks=True,
                               keep_trailing_newline=True, undefined=jinja2.StrictUndefined)


@dataclass(frozen=True)
class Generated:
    files: dict[str, str]        # file name -> text
    table_bytes: int             # const tables in flash; the code itself is not counted

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in self.files.items():
            (folder / name).write_text(text, encoding="utf-8", newline="\n")


def generate(forest: Forest, prefix: str, kernel: str, class_names: tuple[str, ...]) -> Generated:
    """<prefix>_model.h and .c. Raises Unsupported if the kernel cannot hold the forest."""
    forest.validate()
    code = KERNELS[kernel](forest, prefix)
    context = dict(p=prefix, P=prefix.upper(), kernel=kernel, forest=forest, n_trees=len(forest.trees),
                   code=code, class_names=[n.replace("*/", "* /") for n in class_names], base=[int(v) for v in forest.base],
                   number=forest.kind in ("value", "forecast"), scale=f"{2.0**-forest.leaf_shift:.9e}")
    return Generated({f"{prefix}_model.{part}": TEMPLATES.get_template(f"model.{part}.j2").render(context) for part in "hc"},
                     code.table_bytes)
