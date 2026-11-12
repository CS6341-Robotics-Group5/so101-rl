"""Guided run of every test spot for one model. Plain script.

    cd oneshot
    uv run python session.py --model anthropic/claude-sonnet-5.5 --provider claude-on-aws --grip 80
    uv run python session.py --model ... --spots 3,7          # only some spots

Walks the spots in order: tells you which spot to set up, runs one attempt (llm_control.py), records it. Resumable:
spots this model already has a counted attempt for, under the same setup (prompt, limits, demo, grip: see
llm_control.setup_id), are skipped, so you can quit and come back. Ctrl-C stops an attempt; if you say it was your
setup problem, it isn't counted and the same spot comes up again. Any other llm_control.py option passes through.
"""
import argparse
import csv
import os

import llm_control as lc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--port", default="/dev/tty.usbmodem5B901033001")
    p.add_argument("--spots", default="1,2,3,4,5,6,7,8,9,10")
    a, rest = p.parse_known_args()
    argv = ["--model", a.model, "--port", a.port] + rest
    setup = lc.setup_id(lc.parser().parse_args(argv))
    path = os.path.join(lc.HERE, "results.csv")
    rows = [r for r in csv.DictReader(open(path))] if os.path.exists(path) else []
    mine = [r for r in rows if r["model"] == a.model and r["setup"] == setup and r["counted"] == "1"]
    done = {r["scene"] for r in mine}
    spots = [s for s in a.spots.split(",") if s not in done]
    print(f"{a.model}, setup {setup}: {len(done)} spots done, {len(spots)} to go: {', '.join(spots) or '-'}")

    for spot in spots:
        while True:
            ans = input(f"\nSpot {spot}: put the tube on its arrow, arm folded at rest. "
                        "Enter = go, s = skip, q = quit ").strip().lower()
            if ans in ("s", "q"):
                break
            try:
                row = lc.main(argv + ["--scene", spot])
            except SystemExit as e:                     # e.g. couldn't reach the start pose
                print(e)
                continue
            if row is None or row["counted"]:          # None: --dry-run
                mine += [{k: str(v) for k, v in row.items()}] if row else []
                break
            print("Not counted (setup problem): same spot again.")
        if ans == "q":
            break

    placed = sum(int(r["placed"]) for r in mine)
    cost = sum(float(r["cost_usd"] or 0) for r in mine)
    secs = [int(r["seconds"]) for r in mine]
    print(f"\n{a.model}, setup {setup}: placed {placed}/{len(mine)}, ${cost:.2f} total"
          + (f", {sum(secs) / len(secs):.0f} s per attempt" if secs else ""))


if __name__ == "__main__":
    main()
