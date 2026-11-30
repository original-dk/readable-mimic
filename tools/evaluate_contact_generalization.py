"""Evaluate independently specified contact stages on a family of step terrains."""
import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys


def make_task(template, height):
    task = copy.deepcopy(template)
    task["boxes"] = [] if height == 0 else [[.675, 0., height / 2, 1., 0., 0., 0., .55, 1.4, height]]
    stage = task["stages"][0]
    stage.update(contact_tolerance=.025, goal_tolerance=.1, hold_s=.15)
    task["stages"] = [copy.deepcopy(stage)]
    initial_x = sum(target[0] for target in stage["targets"][:2]) / 2
    # Alternate independently specified footholds. z denotes the ankle link origin.
    for x in (.25, .55, .8, 1.15):
        for foot in (0, 1):
            stage = copy.deepcopy(stage)
            stage["targets"][foot][0] = x
            stage["targets"][foot][2] = template["stages"][0]["targets"][foot][2] + (height if .4 <= x <= .95 else 0.)
            stage["goal_xy"] = [sum(target[0] for target in stage["targets"][:2]) / 2 - initial_x, 0.]
            task["stages"].append(stage)
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--heights", default="0,0.08,0.16", help="Comma-separated step heights in metres, including a flat baseline")
    parser.add_argument("--terrain-source", choices=("both", "geometry", "lidar"), default="both")
    parser.add_argument("--duration", type=float, default=40.)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/contact_generalization"))
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    heights = [float(value) for value in args.heights.split(",")]
    if not heights or any(not math.isfinite(h) or h < 0 for h in heights):
        parser.error("heights must be finite and nonnegative")
    if len(set(heights)) != len(heights):
        parser.error("heights must be unique")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    template = json.loads((Path(__file__).resolve().parents[1] / "contact_task.stand.json").read_text())
    sources = ("geometry", "lidar") if args.terrain_source == "both" else (args.terrain_source,)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for height in heights:
        task_path = args.output_dir / f"step_{height:g}.task.json"
        task_path.write_text(json.dumps(make_task(template, height), indent=2))
        for source in sources:
            terrain_name = "flat ground" if height == 0 else f"step {height * 100:g} cm"
            print(f"Evaluating {terrain_name}, source={source}, task={task_path}", flush=True)
            result_path = args.output_dir / f"step_{height:g}.{source}.json"
            invocation = [sys.executable, "-m", "readable_mimic.evaluate_contact", "--checkpoint", args.checkpoint,
                          "--task", str(task_path), "--terrain-source", source, "--duration", str(args.duration),
                          "--output", str(result_path)]
            if not args.viewer:
                invocation.append("--headless")
            subprocess.run(invocation, check=True)
            result = json.loads(result_path.read_text())
            rows.append(dict(height_m=height, source=source, result=result["result"],
                             stages_reached=result["stages_reached"], stages_total=result["stages_total"],
                             elapsed_s=result["elapsed_s"], report=str(result_path)))
            (args.output_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print("height(m)  source    result     stages  seconds")
    for row in rows:
        print(f"{row['height_m']:<10g} {row['source']:<9} {row['result']:<10} "
              f"{row['stages_reached']}/{row['stages_total']}     {row['elapsed_s']:.2f}")


if __name__ == "__main__":
    main()
