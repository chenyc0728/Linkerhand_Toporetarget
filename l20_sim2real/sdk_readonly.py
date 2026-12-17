"""L20 SDK-compatible raw feedback decoder for passive traces and PCAN listen-only.

Run with the tested SDK environment for CAN log/PCAN access. This module never
instantiates LinkerHandApi or calls SDK getters that transmit requests. Position
groups follow the audited SDK 9997c5d implementation. Without confirmed firmware
and per-axis calibration, raw codes remain diagnostic only.
"""

import argparse
import json
import time
from pathlib import Path

from .core import Contract, read_json
from .feedback import FeedbackGroups, JointCalibration


def main():
    import can

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path, help="existing python-can readable recording")
    source.add_argument("--pcan-channel", help="explicit PCAN channel, listen-only")
    parser.add_argument("--can-id", type=lambda s: int(s, 0), required=True)
    parser.add_argument("--bitrate", type=int)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--max-skew-ms", type=float, default=40)
    parser.add_argument("--publish-port", type=int, help="publish live raw feedback to localhost (requires pyzmq)")
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.pcan_channel and (args.bitrate is None or args.seconds <= 0):
        parser.error("live passive capture requires explicit bitrate and positive duration")
    if args.trace and args.publish_port:
        parser.error("historical traces cannot publish live freshness")
    if bool(args.calibration) != bool(args.contract):
        parser.error("provide both contract and calibrated axes or neither")
    groups = FeedbackGroups(args.can_id, args.max_skew_ms)
    mapper = JointCalibration(Contract(args.contract), read_json(args.calibration)) if args.contract else None
    publisher = None
    if args.publish_port:
        import zmq

        publisher = zmq.Context.instance().socket(zmq.PUB)
        publisher.setsockopt(zmq.SNDHWM, 1)
        publisher.bind(f"tcp://127.0.0.1:{args.publish_port}")
    bus = None
    logreader = None
    if args.trace:
        logreader = can.LogReader(str(args.trace))
        frames = iter(logreader)
    else:
        from can.interfaces.pcan import PcanBus
        from can.interfaces.pcan.basic import PCAN_ERROR_OK, PCAN_LISTEN_ONLY, PCAN_PARAMETER_ON

        bus = PcanBus(
            channel=args.pcan_channel, bitrate=args.bitrate, state=can.BusState.PASSIVE, receive_own_messages=False
        )
        try:
            result, value = bus.m_objPCANBasic.GetValue(bus.m_PcanHandle, PCAN_LISTEN_ONLY)
            if result != PCAN_ERROR_OK or value != PCAN_PARAMETER_ON:
                raise RuntimeError("PCAN listen-only readback failed")
        except Exception:
            bus.shutdown()
            raise

        def receive():
            end = time.perf_counter() + args.seconds
            while time.perf_counter() < end:
                msg = bus.recv(timeout=0.05)
                if msg is not None:
                    yield msg

        frames = receive()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    n = snapshots = 0
    skews, snapshot_gaps = [], []
    response_counts = {}
    last_snapshot = None
    first_stamp = None
    try:
        with args.log.open("x", encoding="utf-8") as out:
            for msg in frames:
                host_ns = time.perf_counter_ns()
                # A replay's historical timestamp is retained for group skew;
                # it is never presented as a current host-time measurement.
                stamp = int(msg.timestamp * 1e9) if args.trace else host_ns
                if first_stamp is None:
                    first_stamp = stamp
                n += 1
                row = dict(
                    type="can_rx",
                    can_id=msg.arbitration_id,
                    data=list(msg.data),
                    is_rx=msg.is_rx,
                    error=msg.is_error_frame,
                    remote=msg.is_remote_frame,
                    extended=msg.is_extended_id,
                    adapter_timestamp=msg.timestamp,
                    receive_ns=host_ns if bus else None,
                    trace_relative_ns=stamp - first_stamp if args.trace else None,
                )
                out.write(json.dumps(row) + "\n")
                if msg.is_error_frame or msg.is_remote_frame or msg.is_extended_id:
                    continue
                if msg.arbitration_id == args.can_id and msg.data:
                    group = f"0x{msg.data[0]:02x}"
                    response_counts[group] = response_counts.get(group, 0) + 1
                snapshot = groups.receive(msg.arbitration_id, msg.data, stamp, is_rx=msg.is_rx)
                if snapshot:
                    snapshots += 1
                    skews.append(snapshot["group_skew_ms"])
                    if last_snapshot is not None:
                        snapshot_gaps.append((snapshot["stamp_ns"] - last_snapshot) / 1e6)
                    last_snapshot = snapshot["stamp_ns"]
                    if mapper:
                        mapped = mapper.map(snapshot)
                        if mapped is not None:
                            snapshot = mapped
                    row = dict(
                        type="raw_snapshot",
                        **snapshot,
                        timestamp_source="trace_timestamp" if args.trace else "host_receive",
                        valid=False,
                        synthetic=False,
                        publish_ns=time.perf_counter_ns() if bus else None,
                    )
                    out.write(json.dumps(row) + "\n")
                    if publisher:
                        # Position responses alone cannot establish that the hand
                        # is fault-free. Publish diagnostics, leaving actor gate invalid.
                        publisher.send_json(row)
            from .__main__ import stats

            summary = dict(
                type="summary",
                messages=n,
                complete_groups=snapshots,
                source="trace" if args.trace else "passive_pcan",
                response_counts=response_counts,
                group_skew_ms=stats(skews),
                snapshot_interval_ms=stats(snapshot_gaps),
            )
            out.write(json.dumps(summary) + "\n")
    finally:
        if bus:
            bus.shutdown()
        if logreader:
            logreader.stop()
        if publisher:
            publisher.close(linger=0)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
