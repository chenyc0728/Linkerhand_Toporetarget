"""Measure observer/passive feedback age and dropout on a 50 Hz consumer."""

import argparse
import json
import time
from pathlib import Path

from .__main__ import LatestSubscriber, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    if args.seconds <= 0:
        ap.error("seconds must be positive")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    subscriber = LatestSubscriber(args.port)
    ages, pub_ages, gaps, group_skew = [], [], [], []
    count = valid = missed = 0
    try:
        with args.log.open("x", encoding="utf-8") as f:
            start = time.perf_counter_ns()
            deadline = start
            last_valid = start
            while deadline < start + args.seconds * 1e9:
                time.sleep(max(0, (deadline - time.perf_counter_ns()) / 1e9))
                msg, new = subscriber.latest()
                now = time.perf_counter_ns()
                count += 1
                if msg is None:
                    missed += 1
                else:
                    age = (now - msg["stamp_ns"]) / 1e6
                    pub_age = (now - msg["publish_ns"]) / 1e6
                    ages.append(age)
                    pub_ages.append(pub_age)
                    if new and "group_skew_ms" in msg:
                        group_skew.append(msg["group_skew_ms"])
                    if msg.get("valid") and 0 <= age <= 40:
                        valid += 1
                        if new:
                            gaps.append((now - last_valid) / 1e6)
                            last_valid = now
                    f.write(
                        json.dumps(
                            dict(receive_ns=now, sample_age_ms=age, publish_age_ms=pub_age, new=new, message=msg),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                deadline += 20_000_000
                if deadline < now:
                    # One consumer sample per cycle. Never catch up a backlog.
                    deadline = now + 20_000_000
            gaps.append((time.perf_counter_ns() - last_valid) / 1e6)
            summary = dict(
                samples=count,
                missing=missed,
                fresh_valid=valid,
                valid_ratio=valid / max(count, 1),
                longest_valid_gap_ms=max(gaps),
                sample_age_ms=stats(ages),
                publish_to_consumer_ms=stats(pub_ages),
                group_skew_ms=stats(group_skew),
            )
            f.write(json.dumps(dict(type="summary", **summary)) + "\n")
            print(json.dumps(summary, indent=2))
    finally:
        subscriber.close()


if __name__ == "__main__":
    main()
