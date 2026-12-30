#!/usr/bin/env python3
"""Transcribe Easy English MP3 files into .txt transcripts with faster-whisper.

Usage (from the repository root):
    python scripts/transcribe.py --folder 2026/12
    python scripts/transcribe.py --folder 2026/12 --model small --limit 1
    python scripts/transcribe.py --folder 2026/12 --overwrite --language en

For every ``<name>.mp3`` in the folder a ``<name>.txt`` is written next to it,
unless that .txt already exists (and --overwrite was not given).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe MP3 files in a folder into .txt transcripts (faster-whisper, CPU int8)."
    )
    parser.add_argument(
        "--folder",
        required=True,
        help="Target folder relative to the repository root (e.g. 2026/12).",
    )
    parser.add_argument(
        "--model",
        default="small",
        help="faster-whisper model name (tiny, base, small, medium, large-v3, ...). Default: small",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max files to process in this run (0 = all MP3s missing a .txt). Default: 0",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-transcribe files that already have a .txt transcript.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Force a language code such as en or ko. Default: auto-detect",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="faster-whisper device. Default: cpu",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="faster-whisper compute type. Default: int8",
    )
    return parser.parse_args()


def fmt_ts(seconds: float) -> str:
    """Format seconds as MM:SS (or H:MM:SS when an hour or longer)."""
    total = max(0, int(seconds))
    minutes, sec = divmod(total, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def resolve_folder(folder_arg: str) -> Path:
    folder = Path(folder_arg.strip())
    if not folder.is_absolute():
        folder = REPO_ROOT / folder
    folder = folder.resolve()
    if folder != REPO_ROOT and REPO_ROOT not in folder.parents:
        raise SystemExit(f"error: --folder must be inside the repository root: {folder_arg}")
    return folder


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args()
    folder = resolve_folder(args.folder)

    if not folder.is_dir():
        print(f"error: folder not found: {args.folder} ({folder})", file=sys.stderr)
        return 1

    mp3_files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".mp3"),
        key=lambda p: p.name,
    )
    if not mp3_files:
        print(f"No MP3 files found in {args.folder}.")
        return 0

    existing = [p for p in mp3_files if p.with_suffix(".txt").exists()]
    targets = [
        p for p in mp3_files if args.overwrite or not p.with_suffix(".txt").exists()
    ]
    if args.limit and args.limit > 0:
        targets = targets[: args.limit]

    print(
        f"Folder: {args.folder} | mp3: {len(mp3_files)} | already transcribed: "
        f"{0 if args.overwrite else len(existing)} | to process: {len(targets)} | "
        f"model: {args.model} | language: {args.language or 'auto'}",
        flush=True,
    )

    if not targets:
        print("Nothing to transcribe.")
        return 0

    from faster_whisper import WhisperModel  # imported late so --help works without the package

    t_load = time.time()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    print(
        f"Model '{args.model}' loaded in {time.time() - t_load:.1f}s "
        f"(device={args.device}, compute_type={args.compute_type})",
        flush=True,
    )

    processed = 0
    failed = 0
    total_audio = 0.0
    total_elapsed = 0.0
    script_start = time.time()

    for idx, mp3 in enumerate(targets, start=1):
        out_path = mp3.with_suffix(".txt")
        rel = mp3.relative_to(REPO_ROOT).as_posix()
        print(f"[{idx}/{len(targets)}] {rel}", flush=True)
        started = time.time()
        try:
            segments, info = model.transcribe(
                str(mp3),
                language=args.language,
                beam_size=5,
            )

            lines: list[str] = []
            count = 0
            for seg in segments:
                text = " ".join((seg.text or "").split())
                if not text:
                    continue
                lines.append(f"[{fmt_ts(seg.start)}] {text}")
                count += 1

            elapsed = time.time() - started
            if count == 0:
                print(f"  WARN: no speech segment recognised, .txt not written ({elapsed:.1f}s)", flush=True)
                failed += 1
                continue

            language = info.language or "unknown"
            if args.language:
                language_line = f"{language} (forced)"
            else:
                language_line = f"{language} ({info.language_probability:.2f})"

            header = [
                f"# {mp3.name}",
                f"# model: faster-whisper {args.model} ({args.device}/{args.compute_type})",
                f"# language: {language_line}",
                f"# duration: {fmt_ts(info.duration)}",
                "",
            ]
            content = "\n".join(header + lines) + "\n"

            tmp_path = out_path.with_name(out_path.name + ".tmp")
            tmp_path.write_text(content, encoding="utf-8")
            tmp_path.replace(out_path)

            processed += 1
            total_audio += float(info.duration or 0.0)
            total_elapsed += elapsed
            print(
                f"  -> {out_path.relative_to(REPO_ROOT).as_posix()} | {elapsed:.1f}s | "
                f"{count} segments | language={language_line}",
                flush=True,
            )
        except Exception as exc:  # keep going so one bad file does not stop the batch
            failed += 1
            print(f"  ERROR: {type(exc).__name__}: {exc}", flush=True)

    elapsed_all = time.time() - script_start
    print(
        f"Done: {processed} transcribed, {failed} failed, "
        f"{len(targets) - processed - failed} not written | "
        f"audio {fmt_ts(total_audio)} | transcribe {total_elapsed:.1f}s | total {elapsed_all:.1f}s",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
