"""Measures on a real Mac whether the gateway presses while a page hangs. See README.md. No key, no model."""

import collections
import json
import signal
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[3]
MAIN = "57ce86e0367a46a2c8d8d1f512bc0d1cd9f8fd1c"
HANGS = (300, 600, 1200)  # ms after the gateway first checks the second click
TRIES = 6
PARTS = {
    "precise": {"check": 8, "same": TRIES, "next": TRIES, "normal": 5},
    "simple": {"same": TRIES, "next": TRIES, "normal": 3},
    "main": {"same": TRIES, "next": TRIES, "normal": 3},
}
VERSIONS = ("main", "simple", "precise")
CASES = {
    "same": "both clicks in one reply",
    "next": "the second click in the next reply",
}


def report(rows: dict[str, list[dict]], ending: str) -> None:
    print("\n")
    checks = [row for row in rows["check"] if row["valid"]]
    print(
        f"1. During a hang of 1.2 s: {sum(row['early'] for row in checks)} answers changed before the page did, in "
        f"{sum(row['reads'] for row in checks)} reads and {len(checks)} valid tries of {len(rows['check'])}. After the "
        f"page changed, an answer changed in {sum(row['late'] for row in checks)} tries."
    )
    print(
        "\n2. Delete pressed without a question, also by the replies that repeat it:\n"
    )
    print("| case | hang after the check | main | simple | precise |")
    print("|---|---|---|---|---|")
    for part, case in CASES.items():
        for ms in HANGS:
            cells = []
            for version in VERSIONS:
                results = [
                    row["result"]
                    for row in rows[part]
                    if (row["version"], row["ms"]) == (version, ms)
                    and row["result"] != "not valid"
                ]
                pressed = sum(result.startswith("DELETE") for result in results)
                cells.append(f"{pressed} of {len(results)}")
            print(f"| {case} | {ms} ms | {' | '.join(cells)} |")
    print()
    for part, case in CASES.items():
        count = collections.Counter(
            (row["version"], row["ms"], row["result"]) for row in rows[part]
        )
        for (version, ms, result), number in sorted(count.items()):
            print(f"{number} x {version}, {case}, {ms} ms: {result}")
    for version in VERSIONS:
        off = [
            abs(row["margin"] - row["ms"])
            for part in CASES
            for row in rows[part]
            if row["version"] == version and row["margin"] is not None
        ]
        if off:
            print(
                f"{version}: the page changed at the planned time, give or take {statistics.median(off):.0f} ms, at most {max(off)} ms"
            )
    print("\n3. Pages that do not hang, without the time of the model:\n")
    print(
        "| version | second clicks | needed one more reply | a click did not arrive | from press to press, median / longest |"
    )
    print("|---|---|---|---|---|")
    for version in VERSIONS:
        normal = [row for row in rows["normal"] if row["version"] == version]
        between = [row["between"] for row in normal if row["between"] is not None]
        lost = collections.Counter(row["page"] for row in normal if not row["both"])
        if between:
            print(
                f"| {version} | {len(normal)} | {sum(row['again'] for row in normal)} | {lost.total()} {dict(lost) or ''} | "
                f"{statistics.median(between):.0f} / {max(between):.0f} ms |"
            )
    asked = [row for row in rows["normal"] if row["answered"] is not None]
    silent = collections.Counter(row["page"] for row in asked if not row["answered"])
    waits = sorted(row["wait"] for row in asked)
    if waits:
        print(
            f"\nprecise: no answer in {silent.total()} of {len(asked)} {dict(silent) or ''}; it waited {statistics.median(waits):.0f} ms "
            f"(median), {waits[int(len(waits) * 0.95)]:.0f} ms (95th percentile), {waits[-1]:.0f} ms (longest)"
        )
    gaps = [row["gap"] for row in rows["normal"] if row["gap"] is not None]
    if gaps:
        print(
            f"precise: from the end of the wait to the press {statistics.median(gaps):.0f} ms (median), {max(gaps):.0f} ms (longest)"
        )
    print(f"END{ending}", flush=True)


def main() -> int:
    print("About 11 minutes. Please do not touch the mouse or the keyboard.")
    print("To stop: move the mouse, press any key, or Control-C here.", flush=True)
    rows = collections.defaultdict(list)
    child, stopped, started = None, False, time.monotonic()

    def stop(*args) -> None:
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGINT, stop)
    # The hand may still be on the keyboard at first.
    time.sleep(3)
    sys.path[:0] = [str(REPOSITORY / "examples/sglive"), str(HERE)]
    from watch import Monitor

    try:
        # Also between two versions, when no browser of ours is open.
        monitor = Monitor(stop)  # noqa: F841  kept, as it stops with its last reference
    except RuntimeError as exc:
        sys.exit(f"Not started: {exc}")
    print("Watching the mouse and the keyboard from now on.", flush=True)
    with tempfile.TemporaryDirectory(prefix="sglive-6035-") as folder:
        archive = Path(folder, "main.tar")
        subprocess.run(
            ["git", "-C", REPOSITORY, "archive", "-o", archive, MAIN]
            + ["examples/sglive/gateway"],
            check=True,
        )
        for version in ("main", "simple"):
            with tarfile.open(archive) as tar:
                tar.extractall(Path(folder, version), filter="data")
        subprocess.run(
            ["git", "apply", HERE / "simple_rule.patch"],
            cwd=Path(folder, "simple"),
            check=True,
        )
        places = {
            "precise": REPOSITORY / "examples/sglive",
            "simple": Path(folder, "simple/examples/sglive"),
            "main": Path(folder, "main/examples/sglive"),
        }
        for version, parts in PARTS.items():
            if stopped:
                break
            # Its own group, so that Control-C reaches it only through stop.
            child = subprocess.Popen(
                [sys.executable, HERE / "second_click.py", places[version]]
                + [json.dumps(parts), json.dumps(HANGS)],
                stdout=subprocess.PIPE,
                text=True,
                process_group=0,
            )
            if stopped:
                stop()
            for line in child.stdout:
                if line.startswith("ROW "):
                    row = json.loads(line[4:])
                    rows[row["part"]].append({"version": version, **row})
                    print(f"\r{sum(map(len, rows.values()))} tries", end="", flush=True)
                else:
                    print(f"\n{version}: {line.strip()}", flush=True)
            stopped = bool(child.wait()) or stopped
    minutes = (time.monotonic() - started) / 60
    report(
        rows, f" after {minutes:.1f} minutes" + (", STOPPED EARLY" if stopped else "")
    )
    return int(stopped)


if __name__ == "__main__":
    sys.exit(main())
