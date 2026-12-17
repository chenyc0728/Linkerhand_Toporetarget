"""Compare the audited SDK's position reader against a fake received-frame cache."""

import argparse
import ast
import json
import time
from pathlib import Path
from types import SimpleNamespace

from .__main__ import stats
from .feedback import GROUPS, FeedbackGroups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdk", type=Path, required=True)
    ap.add_argument("--cycles", type=int, default=30)
    ap.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    if args.cycles < 1:
        ap.error("positive cycle count required")
    source = args.sdk / "LinkerHand/core/can/linker_hand_l20_can.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LinkerHandL20Can")
    names = {"get_current_status", "process_response"}
    nodes = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    decoder = FeedbackGroups(0x28, max_skew_ms=100)
    state = SimpleNamespace(can_id=0x28, x01=[-1] * 5, x02=[-1] * 5, x03=[-1] * 5, x04=[-1] * 5)
    elapsed, skews = [], []
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("x", encoding="utf-8") as out:
        for cycle in range(args.cycles):
            calls = []
            snapshots = []

            def fake_send(group, payload, sleep, calls=calls, snapshots=snapshots, cycle=cycle):
                if group not in GROUPS or payload != [] or sleep != 0.01:
                    raise ValueError("SDK position-query format differs from audited source")
                calls.append(group)
                # Supply mock answers only. The SDK method's four sleep values
                # remain intact. No can.Message, bus or SDK constructor is used.
                stamp = time.perf_counter_ns()
                answer = [group] + [cycle % 256] * 5
                namespace["process_response"](state, SimpleNamespace(arbitration_id=0x28, data=answer))
                result = decoder.receive(0x28, answer, stamp)
                if result:
                    snapshots.append(result)
                time.sleep(sleep)

            state.send_command = fake_send
            start = time.perf_counter_ns()
            sdk_codes = namespace["get_current_status"](state)
            duration_ms = (time.perf_counter_ns() - start) / 1e6
            assert calls == list(GROUPS) and len(snapshots) == 1
            assert sdk_codes == snapshots[0]["codes"]
            elapsed.append(duration_ms)
            skews.append(snapshots[0]["group_skew_ms"])
            out.write(
                json.dumps(
                    dict(
                        cycle=cycle,
                        source="mock_sdk_cache",
                        query_codes=calls,
                        duration_ms=duration_ms,
                        snapshot=snapshots[0],
                    )
                )
                + "\n"
            )
        summary = dict(
            type="summary",
            cycles=args.cycles,
            sdk_source=str(source),
            fake_query_cycle_ms=stats(elapsed),
            fake_group_skew_ms=stats(skews),
        )
        out.write(json.dumps(summary) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
