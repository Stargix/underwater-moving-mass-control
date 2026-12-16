"""Resume the Option 1 CPU experiments and report progress in the terminal."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep

OUTPUT = Path("outputs")
NOMINAL = "thibault_rov_provisional"
SLOW = "charlie_sensitivity_slew_only"
A = "cascade_filtered:filtered_preview_60"
B = "mpc:offline_slew_mpc"
C = "mpc:offline_calibrated_mpc"
NONLINEAR = ("nmpc:offline_slew_nmpc", "nmpc:offline_calibrated_nmpc")
PAIRED = ("depth_first", "aligned")
SEPARATED = ("depth_first", "aligned", "turn_first")
ARCHIVE = OUTPUT / "option1-confirmatory-wsl-20261207/source_snapshot.tar.gz"
ARCHIVE_HASH = "fe213f9d929e7ad65e19604bbd689c5545bede5e1bc12fa0d7a4b20e29fb4002"


@dataclass(frozen=True)
class Batch:
    stage: str
    path: Path
    flags: tuple
    total: int
    weight: int

    def rows(self):
        summary = self.path / "summary.json"
        return json.loads(summary.read_text()) if summary.exists() else []


def batch(
    stage,
    path,
    cases,
    *,
    controllers=(A, B, C),
    seeds=(41,),
    plants=(NOMINAL,),
    turn=8,
    depth=16,
    isolated=None,
    extra=(),
):
    flags = [
        "--cases",
        *cases,
        "--turn-durations",
        str(turn),
        "--depth-durations",
        str(depth),
        "--seeds",
        *map(str, seeds),
    ]
    for controller in controllers:
        flags.extend(("--controller", f"rov_mjlab.controllers.{controller}"))
    if plants != (NOMINAL,):
        for plant in plants:
            flags.extend(("--plant-config", f"configs/{plant}.yaml"))
    if stage != "development":
        flags.extend(
            (
                "--position-noise",
                "0.005",
                "--position-delay",
                "0.08",
                "--velocity-filter-s",
                "0.5",
                "--command-delay",
                "0.04",
                "--computation-latency",
                "0.02",
            )
        )
    if isolated:
        flags.append(f"--{isolated}-isolated")
    flags.extend(extra)
    count = len(cases) * len(controllers) * len(seeds) * len(plants)
    count *= {None: 1, "only": 2, "include": 3}[isolated]
    return Batch(
        stage,
        OUTPUT / path,
        tuple(flags),
        count,
        10 if all(c in NONLINEAR for c in controllers) else 1,
    )


def paper_batches(report):
    for turn in (12, 8, 6):
        for depth in (24, 16, 12):
            for isolated in (False, True):
                label = "isolated" if isolated else "combined"
                cases = SEPARATED if isolated else (*SEPARATED, "depth_leads", "depth_lags")
                # Keep the original case order and output indexes for existing shards.
                if not isolated:
                    cases = ("depth_first", "depth_leads", "aligned", "depth_lags", "turn_first")
                yield batch(
                    "development",
                    f"option1-parallel-matrix-20261207/turn{turn}_depth{depth}_{label}",
                    cases,
                    controllers=("cascade:cascade_full_rail_preview_30", B, C),
                    seeds=(7,),
                    turn=turn,
                    depth=depth,
                    isolated="only" if isolated else None,
                )
    for seed in range(41, 49):
        yield batch(
            "confirmation",
            f"option1-confirmatory-wsl-20261207/seed_{seed}",
            PAIRED,
            seeds=(seed,),
            plants=(NOMINAL, SLOW),
            isolated="include",
        )
    yield batch(
        "spatial",
        "option1-reserved-wsl-20261207",
        ("spatial_s_mirror", "spatial_s_variable_speed"),
        seeds=(51, 52, 53, 54),
    )
    yield batch(
        "coordination",
        "wsl-final-fixed-rail-20261207",
        PAIRED,
        controllers=("mpc_fixed_rail:FixedRailMPC",),
        plants=(SLOW,),
    )
    for controller in NONLINEAR:
        for case in PAIRED:
            yield batch(
                "solver",
                f"wsl-final-{controller.split(':')[1]}-{case}-20261207",
                (case,),
                controllers=(controller,),
                plants=(SLOW,),
            )
        yield batch(
            "solver",
            report / f"{controller.split(':')[1]}-reversal",
            ("depth_reversal",),
            controllers=(controller,),
        )
    yield batch("solver", report / "mpc-reversal", ("depth_reversal",), controllers=(B, C))
    for tag, plants, extra in (
        ("servo", ("charlie_sensitivity_servo_only",), ()),
        ("thrust", ("charlie_sensitivity_weak_thrusters",), ()),
        ("half-step", ("charlie_half_timestep",), ()),
        ("ascent", (SLOW,), ("--depth-distance", "-0.25")),
        ("right-turn", (SLOW,), ("--directions", "-1")),
        ("cross-current", (SLOW,), ("--current", "0", "-0.03", "0")),
    ):
        yield batch("sensitivity", report / tag, PAIRED, plants=plants, extra=extra)


def source_hash(source):
    digest = hashlib.sha256()
    for path in sorted((source / "rov_mjlab").rglob("*.py")):
        digest.update(str(path.relative_to(source.parent)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare_sources(report):
    sources = {
        "development": report / "map-source/src",
        "evaluation": report / "evaluation-source/src",
    }
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_HASH:
        raise ValueError(f"Unexpected contents in {ARCHIVE}")
    for stage, source in sources.items():
        if source.exists():
            continue
        temporary = source.parent.with_suffix(".tmp")
        temporary.mkdir()
        if stage == "development":
            archive = temporary / "map.tar"
            subprocess.run(["git", "archive", "-o", str(archive), "a8b5cfc", "src"], check=True)
            with tarfile.open(archive) as stream:
                stream.extractall(temporary, filter="data")
            archive.unlink()
        else:
            (temporary / "src").mkdir()
            with tarfile.open(ARCHIVE) as stream:
                stream.extractall(temporary / "src", filter="data")
        temporary.rename(source.parent)
    return sources


def verify_sources(batches, sources):
    hashes = {name: source_hash(path) for name, path in sources.items()}
    for job in batches:
        expected = hashes["development" if job.stage == "development" else "evaluation"]
        for metadata in job.path.glob("*/plant_*/*/*/metadata.json"):
            recorded = json.loads(metadata.read_text())["source_sha256"]
            if recorded == expected:
                continue
            # These prior runs used the archived package outside the standard src layout.
            legacy = (
                job.stage in {"confirmation", "spatial", "coordination"}
                and recorded == hashlib.sha256(b"").hexdigest()
            )
            if not legacy:
                raise ValueError(f"Source mismatch in {metadata}")
    return hashes


def write_index(report, batches, hashes):
    counts = {}
    rows = []
    for job in batches:
        current = job.rows()
        done, total = counts.get(job.stage, (0, 0))
        counts[job.stage] = (done + len(current), total + job.total)
        rows.extend(dict(row, stage=job.stage, shard=str(job.path)) for row in current)
    for stage in counts:
        if stage == "sensitivity":
            # Each intervention already has its own summary and settings.
            continue
        directory = report / "index" / stage
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.json").write_text(
            json.dumps([r for r in rows if r["stage"] == stage])
        )
        (directory / "settings.json").write_text(json.dumps({"depth_distance": 0.25}))
    (report / "progress.json").write_text(
        json.dumps({"counts": counts, "sources": hashes}, indent=2)
    )
    return counts


def run(batches, report, sources, hashes, workers, interval):
    pending = [job for job in batches if len(job.rows()) < job.total]
    active = {}
    started = monotonic()
    initial = sum(len(job.rows()) * job.weight for job in batches)
    total_weight = sum(job.total * job.weight for job in batches)
    next_report = 0
    try:
        while pending or active:
            for job, (process, log) in list(active.items()):
                if process.poll() is None:
                    continue
                log.close()
                del active[job]
                if process.returncode or len(job.rows()) != job.total:
                    raise RuntimeError(f"Incomplete batch {job.path}. See {job.path}.log")
            while pending and len(active) < workers:
                job = pending.pop(0)
                stage = "development" if job.stage == "development" else "evaluation"
                env = dict(
                    os.environ,
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    PYTHONPATH=str(sources[stage].resolve()),
                )
                log_path = job.path.with_suffix(".log")
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log = log_path.open("a")
                command = [
                    sys.executable,
                    "scripts/run_spatial_benchmark.py",
                    *job.flags,
                    "--output",
                    str(job.path),
                    "--resume",
                ]
                active[job] = (
                    subprocess.Popen(
                        command, env=env, stdout=log, stderr=log, start_new_session=True
                    ),
                    log,
                )
            now = monotonic()
            if now >= next_report:
                counts = write_index(report, batches, hashes)
                weighted = sum(len(job.rows()) * job.weight for job in batches)
                produced = weighted - initial
                eta = (
                    "estimating"
                    if produced <= 0
                    else f"~{(total_weight - weighted) * (now - started) / produced / 60:.0f} min"
                )
                total_done = sum(done for done, _ in counts.values())
                print(
                    f"{total_done}/{sum(job.total for job in batches)} | ETA {eta} | "
                    + "  ".join(
                        f"{stage} {done}/{total}" for stage, (done, total) in counts.items()
                    ),
                    flush=True,
                )
                next_report = now + interval
            if pending or active:
                sleep(1)
    finally:
        for process, _ in active.values():
            if process.poll() is None:
                process.terminate()
        for process, log in active.values():
            process.wait()
            log.close()
        write_index(report, batches, hashes)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--status", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="Check settings and provenance without simulating"
    )
    args = parser.parse_args()
    if args.workers < 1 or args.interval <= 0:
        parser.error("workers and interval must be positive")
    report = OUTPUT / "paper-option-1"
    batches = list(paper_batches(Path("paper-option-1/extra")))
    if args.status:
        for stage in dict.fromkeys(job.stage for job in batches):
            jobs = [job for job in batches if job.stage == stage]
            print(
                f"{stage}: {sum(len(job.rows()) for job in jobs)}/{sum(job.total for job in jobs)}"
            )
        return
    report.mkdir(parents=True, exist_ok=True)
    with (report / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Paper experiments are already running")
        sources = prepare_sources(report)
        hashes = verify_sources(batches, sources)
        from run_spatial_benchmark import argument_parser, check_saved_settings

        trial_parser = argument_parser()
        for job in batches:
            trial_args = trial_parser.parse_args([*job.flags, "--output", str(job.path)])
            check_saved_settings(trial_args)
            if len(job.rows()) > job.total:
                parser.error(f"Too many records in {job.path}")
            for profile in trial_args.plant_config or [trial_args.config]:
                if not Path(profile).is_file():
                    parser.error(f"Missing plant configuration {profile}")
        if args.check:
            counts = write_index(report, batches, hashes)
            print(
                f"Checked {len(batches)} batches: {sum(x[0] for x in counts.values())}/"
                f"{sum(x[1] for x in counts.values())} trials already saved."
            )
            return
        try:
            run(batches, report, sources, hashes, args.workers, args.interval)
        except KeyboardInterrupt:
            print("Paused. Run the same command to resume.")
            raise SystemExit(130) from None
    print(f"All experiment batches complete. Indexes: {report / 'index'}")


if __name__ == "__main__":
    main()
