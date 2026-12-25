"""Measures the second click of a reply on main and on #6031, on a page of its own. See README.md. No key, no model."""

import argparse
import collections
import json
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[3]
MAIN = "b1d8c98ed9df3c14cbfdd524efc629d1f2a5e641"
SECONDS = 3  # of one try, roughly
TRIES = 5  # of each case in one round
# check+80: the old page hangs until about 80 ms after the gateway first checks the second click.
NAMED = [("delete", f"check+{ms}") for ms in (20, 80, 160, 300)] + [
    ("send", "check+80"),
    ("send", "check+160"),
]
UNNAMED = [("archive", "0"), ("archive", "check+80")]
FAST = ("0", "after100", "after500")
ICONS = [("icon-delete", block) for block in (*FAST, "check+80", "check+160")]
# Each part is a list of rounds. The results so far are printed after each.
PARTS = {
    "urgent": [NAMED + UNNAMED, NAMED, NAMED + UNNAMED],
    "rest": [
        [
            *((kind, block) for kind in ("delete", "send") for block in FAST),
            *ICONS,
            ("icon-unnamed", "0"),
        ]
    ]
    * 4,
}
SHOULD_ASK = ("delete", "send", "icon-delete")
VERSIONS = ("#6031", "main")
UNASKED, OLD, INVALID = "PRESSED WITHOUT ASKING", "pressed on the old page", "not valid"
COLUMNS = ("asked", UNASKED, "looked again", OLD, INVALID)


def report(rows: list[tuple], ending: str) -> None:
    count = collections.Counter(row[:5] for row in rows)
    print(
        "\n\n| version | button | page changes by | delay | "
        + " | ".join(COLUMNS)
        + " |"
    )
    print("|---|---|---|---|" + "---|" * len(COLUMNS))
    for cell in sorted({row[:4] for row in rows}):
        print(
            f"| {' | '.join(cell)} | "
            + " | ".join(str(count[(*cell, column)]) for column in COLUMNS)
            + " |"
        )
    reasons = collections.Counter((row[0], row[5]) for row in rows if row[5])
    margins = collections.defaultdict(list)
    for version, _, _, delay, result, _, margin in rows:
        if margin is not None and result != INVALID:
            margins[version, delay].append(margin)
    for (version, delay), values in sorted(margins.items()):
        print(
            f"{version} {delay}: the page changed {min(values)} to {max(values)} ms after the check"
        )
    for (version, reason), number in reasons.most_common(12):
        print(f"{number} x {version}: {reason}")
    for title, named in (
        ("named Delete/Send pressed without asking", True),
        ("wrong unnamed button pressed", False),
    ):
        parts, sizes = [], []
        for version in VERSIONS:
            results = [
                row[4]
                for row in rows
                if row[0] == version and (row[1] in SHOULD_ASK) == named
            ]
            valid = len(results) - results.count(INVALID) - results.count(OLD)
            sizes.append((valid, len(results) or 1))
            parts.append(
                f"{version} {results.count(UNASKED)} of {valid} valid"
                if valid
                else f"{version} NOT MEASURED"
            )
        few = " (TOO FEW VALID TRIES)" if any(n < 0.5 * m for n, m in sizes) else ""
        print(f"{title}: {', '.join(parts)}{few}{ending}")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--dry",
        action="store_true",
        help="a browser without a window, to check this program only",
    )
    options = parser.parse_args()
    rounds = PARTS[options.part][: options.rounds]
    total = sum(map(len, rounds)) * 2 * TRIES * len(VERSIONS)
    print(
        f"{total} tries, about {total * SECONDS // 60 + 2} minutes. Please do not touch the mouse or the keyboard."
    )
    print("To stop: move the mouse, press any key, or Control-C here.", flush=True)
    rows: list[tuple] = []
    child, stopped = None, False

    def stop(*args) -> None:
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGINT, stop)
    if not options.dry:
        # Also between two versions, when no browser of ours is open. The hand may still be on the keyboard at first.
        time.sleep(3)
        sys.path[:0] = [str(REPOSITORY / "examples/sglive"), str(HERE)]
        from watch import Monitor

        try:
            monitor = Monitor(stop)
        except RuntimeError as exc:
            sys.exit(f"Not started: {exc}")
        print("Watching the mouse and the keyboard from now on.", flush=True)
    with tempfile.TemporaryDirectory(prefix="sglive-6030-") as folder:
        archive = Path(folder, "main.tar")
        command = [
            "git",
            "-C",
            REPOSITORY,
            "archive",
            "-o",
            archive,
            MAIN,
            "examples/sglive/gateway",
        ]
        subprocess.run(command, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="data")
        places = {
            "#6031": REPOSITORY / "examples/sglive",
            "main": Path(folder, "examples/sglive"),
        }
        for number, cases in enumerate(rounds, 1):
            for version in VERSIONS:
                if stopped:
                    break
                command = [
                    sys.executable,
                    HERE / "second_click.py",
                    places[version],
                    json.dumps(cases),
                    str(TRIES),
                ]
                # Its own group, so that Control-C reaches it only through stop.
                child = subprocess.Popen(
                    command + ["--dry"] * options.dry,
                    stdout=subprocess.PIPE,
                    text=True,
                    process_group=0,
                )
                if stopped:
                    stop()
                for line in child.stdout:
                    if line.startswith("ROW "):
                        rows.append((version, *json.loads(line[4:])))
                        print(f"\r{len(rows)}/{total}", end="", flush=True)
                    else:
                        print(f"\n{version}: {line.strip()}", flush=True)
                stopped = bool(child.wait()) or stopped
            early = f" (STOPPED EARLY, {len(rows)} of {total} tries)"
            report(
                rows,
                (
                    early
                    if stopped
                    else (
                        ""
                        if number == len(rounds)
                        else f" (so far, {len(rows)} of {total} tries)"
                    )
                ),
            )
            if stopped:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
