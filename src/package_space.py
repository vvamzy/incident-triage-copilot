"""Assemble a self-contained Space directory from `space/` and shared `src/` modules."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

TRANSFORMER_REQUIREMENTS = (
    "# Required when the published model uses the transformer backend\n"
    "torch>=2.2\n"
    "transformers>=4.46,<6.0\n"
    "safetensors>=0.4\n"
)


def package_space(
    space_dir: Path,
    src_dir: Path,
    output_dir: Path,
    hf_user: str,
    backend: str = "sklearn",
) -> list[str]:
    """Copy Space files, shared modules and configure username/backend."""
    if not hf_user or "{{" in hf_user:
        raise ValueError("A concrete Hugging Face username is required")
    if output_dir.resolve() in (space_dir.resolve(), src_dir.resolve()):
        raise ValueError("output_dir must not overwrite source directories")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in space_dir.iterdir():
        if path.is_file():
            shutil.copy2(path, output_dir / path.name)

    for module in ("inference.py", "taxonomy.py"):
        shutil.copy2(src_dir / module, output_dir / module)

    written: list[str] = []
    for path in sorted(output_dir.iterdir()):
        if path.suffix in (".py", ".md", ".txt"):
            content = path.read_text(encoding="utf-8")
            if "{{HF_USERNAME}}" in content:
                path.write_text(content.replace("{{HF_USERNAME}}", hf_user), encoding="utf-8")
            written.append(path.name)

    if backend == "transformer":
        req = output_dir / "requirements.txt"
        req.write_text(
            req.read_text(encoding="utf-8").rstrip() + "\n\n" + TRANSFORMER_REQUIREMENTS,
            encoding="utf-8",
        )

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package the Gradio Space for deployment")
    parser.add_argument("--space-dir", type=Path, default=Path("space"))
    parser.add_argument("--src-dir", type=Path, default=Path("src"))
    parser.add_argument("--output-dir", type=Path, default=Path("dist/space"))
    parser.add_argument("--hf-user", default=os.environ.get("HF_USERNAME", ""))
    parser.add_argument("--backend", choices=("sklearn", "transformer"), default="sklearn")
    args = parser.parse_args(argv)

    files = package_space(args.space_dir, args.src_dir, args.output_dir, args.hf_user, args.backend)
    print(f"Packaged Space ({args.backend}) -> {args.output_dir}: {', '.join(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
