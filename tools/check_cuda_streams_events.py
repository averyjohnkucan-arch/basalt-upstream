#!/usr/bin/env python3
"""Verify non-test CUDA streams are non-blocking and non-timed events disable timing.

Checks three invariants across non-test files under include/ and src/:
  1. No bare cudaStreamCreate(...) calls: use cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)
     or cudaStreamCreateWithPriority(..., cudaStreamNonBlocking, ...).
  2. Bare cudaEventCreate(...) is allowed only for events timed with cudaEventElapsedTime(...);
     synchronization-only events must use cudaEventCreateWithFlags(..., cudaEventDisableTiming).
  3. No event created with cudaEventDisableTiming is passed to cudaEventElapsedTime(...).
"""
from pathlib import Path
import re
import subprocess
import sys

TEST_RE = re.compile(
    r"(^tests/|_test[._]|_bench[._]|_parity|parity_|parity\.|/test_|kernel_test\.|cases\.inc$|prefill_ffn_stq_peer\.inc$)"
)

# Non-test files where cudaEventCreate(...) creates timing events whose cudaEventElapsedTime(...)
# calls live in a sibling translation unit of the same model directory.
TIMED_EVENT_CROSS_TU_ALLOW = {
    "src/models/deepseek41/prefill_ffn.cpp",
    "src/models/deepseek41/dspark_load.cpp",
    "src/models/deepseek41/prefill_impl_lifecycle.inc",
}

DISABLE_TIMING_RE = re.compile(
    r"cudaEventCreateWithFlags\s*\(\s*&([A-Za-z_][A-Za-z0-9_.\->\[\]]*)\s*,\s*[^)]*cudaEventDisableTiming"
)
ELAPSED_RE = re.compile(r"cudaEventElapsedTime\s*\(\s*[^,]+,\s*([^,]+),\s*([^)]+)\)")


def root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def git_ls(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "include", "src"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [
        p for p in out.splitlines()
        if p.endswith((".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc"))
        and not TEST_RE.search(p)
    ]


def strip_line_comment(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def base_ident(expr: str) -> str:
    # Normalize e.g. "cd.stage_host[0]" -> "stage_host", "p->sync_ev" -> "sync_ev"
    s = re.sub(r"\[[^\]]*\]", "", expr.strip())
    parts = re.split(r"(?:\.|->)", s)
    return parts[-1].strip()


def main() -> int:
    root = root_dir()
    files = git_ls(root)
    bad = 0

    # Collect per-directory elapsed-time event identifiers and per-file contents.
    dir_elapsed_idents: dict[str, set[str]] = {}
    file_texts: dict[str, str] = {}
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        file_texts[rel] = text
        parent = str(Path(rel).parent)
        s = dir_elapsed_idents.setdefault(parent, set())
        for m in ELAPSED_RE.finditer(text):
            for arg in (m.group(1), m.group(2)):
                ident = base_ident(arg)
                if len(ident) >= 4:  # ignore trivial loop/local aliases like a, b, e0
                    s.add(ident)

    for rel, text in file_texts.items():
        has_elapsed = "cudaEventElapsedTime(" in text
        parent = str(Path(rel).parent)
        elapsed_idents = dir_elapsed_idents.get(parent, set())
        stripped_lines = [strip_line_comment(raw) for raw in text.splitlines()]

        for lineno, code in enumerate(stripped_lines, 1):
            if "cudaStreamCreate(" in code:
                print(
                    f"{rel}:{lineno}: bare cudaStreamCreate(...): use cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)",
                    file=sys.stderr,
                )
                bad += 1

            if "cudaEventCreate(" in code and not has_elapsed and rel not in TIMED_EVENT_CROSS_TU_ALLOW:
                print(
                    f"{rel}:{lineno}: bare cudaEventCreate(...) in file with no cudaEventElapsedTime(...): "
                    f"use cudaEventCreateWithFlags(..., cudaEventDisableTiming)",
                    file=sys.stderr,
                )
                bad += 1

        stripped_text = "\n".join(stripped_lines)
        for m in DISABLE_TIMING_RE.finditer(stripped_text):
            ident = base_ident(m.group(1))
            if len(ident) >= 4 and ident in elapsed_idents:
                lineno = stripped_text.count("\n", 0, m.start()) + 1
                print(
                    f"{rel}:{lineno}: event '{m.group(1)}' created with cudaEventDisableTiming "
                    f"matches identifier used in cudaEventElapsedTime(...) under {parent}",
                    file=sys.stderr,
                )
                bad += 1

    if bad:
        print(f"cuda streams/events: {bad} issue(s) found (tools/check_cuda_streams_events.py)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
