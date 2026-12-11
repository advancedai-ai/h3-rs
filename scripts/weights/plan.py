#!/usr/bin/env python3
"""Presigned plan for `h3 weights fetch --plan` (also ltx / longlive weights).

    plan.py TREE[@REV] ... > plan.json      # every key under weights/TREE/[REV/]
    plan.py --hours 12 h3-base h3-rs/tables > plan.json

Writes a JSON object of fv-weights keys to presigned GET URLs. Run it where
the R2 credentials are (scripts/vast/r2.py's env); a box gets only the plan,
never a key. The URLs are credentials: keep the file out of logs and repos.
Without @REV every revision folder of the tree is listed: the engine's table
picks its pinned one.
"""
import json, os, sys

hours = 6
args = sys.argv[1:]
if args[:1] == ["--hours"]:
    hours, args = float(args[1]), args[2:]
if not args:
    sys.exit(__doc__)
exec(open(os.path.join(os.path.dirname(__file__), "..", "vast", "r2.py")).read())
plan = {}
for spec in args:
    tree, _, rev = spec.partition("@")
    pre = f"weights/{tree}/" + (f"{rev}/" if rev else "")
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket="fv-weights", Prefix=pre):
        for o in page.get("Contents", []):
            plan[o["Key"]] = s3.generate_presigned_url(
                "get_object", Params={"Bucket": "fv-weights", "Key": o["Key"]}, ExpiresIn=int(hours * 3600))
            n += 1
    if not n:
        sys.exit(f"{spec}: nothing under {pre}")
    print(f"{spec}: {n} keys", file=sys.stderr)
json.dump(plan, sys.stdout, indent=0)
