"""Assemble a self-contained Space directory (free Static or Gradio) from repo sources."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from .export_web_model import export_web_model

TRANSFORMER_REQUIREMENTS = (
    "# Required when the published model uses the transformer backend\n"
    "torch>=2.2\n"
    "transformers>=4.46,<6.0\n"
    "safetensors>=0.4\n"
)


def copy_tree(source_dir: Path, output_dir: Path) -> list[str]:
    """Copy all files from source_dir into output_dir, substituting HF_USERNAME."""
    written: list[str] = []
    for path in sorted(source_dir.iterdir()):
        if not path.is_file():
            continue
        content = (
            path.read_text(encoding="utf-8")
            if path.suffix in (".py", ".md", ".txt", ".html", ".js", ".css")
            else None
        )
        target = output_dir / path.name
        if content is not None:
            target.write_text(content, encoding="utf-8")
        else:
            shutil.copy2(path, target)
        written.append(path.name)
    return written


def substitute_username(output_dir: Path, hf_user: str) -> None:
    """Replace the {{HF_USERNAME}} placeholder in text files."""
    for path in output_dir.iterdir():
        if path.is_file() and path.suffix in (".py", ".md", ".txt", ".html", ".js", ".css"):
            content = path.read_text(encoding="utf-8")
            if "{{HF_USERNAME}}" in content:
                path.write_text(content.replace("{{HF_USERNAME}}", hf_user), encoding="utf-8")


def package_space(
    static_dir: Path,
    gradio_dir: Path,
    src_dir: Path,
    output_dir: Path,
    hf_user: str,
    sdk: str = "static",
    backend: str = "sklearn",
    model_dir: Path | None = None,
) -> list[str]:
    """Package either the free Static Space or the Gradio Space into output_dir."""
    if not hf_user or "{{" in hf_user:
        raise ValueError("A concrete Hugging Face username is required")
    if output_dir.resolve() in (static_dir.resolve(), gradio_dir.resolve(), src_dir.resolve()):
        raise ValueError("output_dir must not overwrite source directories")
    if sdk not in ("static", "gradio"):
        raise ValueError(f"Unsupported Space SDK: {sdk!r}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if sdk == "static":
        files = copy_tree(static_dir, output_dir)
        if backend != "sklearn" or model_dir is None:
            raise ValueError("Static Space requires a trained sklearn backend and --model-dir")
        export_web_model(model_dir, output_dir / "triage_web.json")
        files.append("triage_web.json")
    else:
        files = copy_tree(gradio_dir, output_dir)
        for module in ("inference.py", "taxonomy.py"):
            shutil.copy2(src_dir / module, output_dir / module)
            files.append(module)
        if backend == "transformer":
            req = output_dir / "requirements.txt"
            req.write_text(
                req.read_text(encoding="utf-8").rstrip() + "\n\n" + TRANSFORMER_REQUIREMENTS,
                encoding="utf-8",
            )

    substitute_username(output_dir, hf_user)
    return sorted(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package the Hugging Face Space")
    parser.add_argument("--static-dir", type=Path, default=Path("static"))
    parser.add_argument("--gradio-dir", type=Path, default=Path("space"))
    parser.add_argument("--src-dir", type=Path, default=Path("src"))
    parser.add_argument("--output-dir", type=Path, default=Path("dist/space"))
    parser.add_argument("--hf-user", default=os.environ.get("HF_USERNAME", ""))
    parser.add_argument("--sdk", choices=("static", "gradio"), default="static")
    parser.add_argument("--backend", choices=("sklearn", "transformer"), default="sklearn")
    parser.add_argument("--model-dir", type=Path, default=Path("dist/model"))
    args = parser.parse_args(argv)

    files = package_space(
        static_dir=args.static_dir,
        gradio_dir=args.gradio_dir,
        src_dir=args.src_dir,
        output_dir=args.output_dir,
        hf_user=args.hf_user,
        sdk=args.sdk,
        backend=args.backend,
        model_dir=args.model_dir,
    )
    print(f"Packaged {args.sdk} Space -> {args.output_dir}: {', '.join(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
