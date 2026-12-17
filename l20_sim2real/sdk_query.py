"""Bounded L20 V10/V11 protocol queries using PCAN without SDK initialization.

Only one-byte requests from the manufacturer V1.0.6 query table are permitted.
The device is addressed unicast; no position, parameter or fault-clear payload
exists in this module. Keep the GUI and other CAN clients closed during queries.
"""

import argparse
import json
import time
from pathlib import Path

from .__main__ import stats
from .core import Contract, read_json
from .feedback import FeedbackGroups, JointCalibration, feedback_to_gui

POSITION = (0x01, 0x02, 0x03, 0x06)
FAULT = (0x19, 0x1A, 0x1B, 0x1E)
TEMPERATURE = (0x21, 0x22, 0x23, 0x26)
CURRENT = (0x11, 0x12, 0x13, 0x16)
VERSION = (0xC1, 0xC2, 0xC3, 0xC4)
LENGTHS = {code: 6 for code in POSITION + FAULT + TEMPERATURE + CURRENT}
LENGTHS.update({0xC1: 4, 0xC2: 4, 0xC3: 2, 0xC4: 4})
LENGTHS.update({code: 7 for code in range(0x41, 0x46)})  # serial finger position query


class ReadOnlyQueryBus:
    def __init__(self, bus, can_id, can_module, timeout_s=0.05):
        if not 0 <= can_id < 0xFF or timeout_s <= 0:
            raise ValueError("unicast hand ID and positive timeout required")
        self.bus = bus
        self.can_id = can_id
        self.can = can_module
        self.timeout_s = timeout_s

    def query(self, code):
        if code not in LENGTHS:
            raise ValueError(f"not an approved one-byte query: 0x{code:02X}")
        # Reject queued traffic rather than accepting a response from another
        # client or a previous request. This reader assumes exclusive CAN use.
        if self.bus.recv(timeout=0) is not None:
            raise RuntimeError("unexpected queued CAN traffic; stop other clients")
        request = self.can.Message(arbitration_id=self.can_id, is_extended_id=False, data=bytes([code]))
        sent_ns = time.perf_counter_ns()
        self.bus.send(request, timeout=self.timeout_s)
        send_return_ns = time.perf_counter_ns()
        end = sent_ns + int(self.timeout_s * 1e9)
        while time.perf_counter_ns() < end:
            msg = self.bus.recv(timeout=max(0, (end - time.perf_counter_ns()) / 1e9))
            if msg is None:
                break
            if (
                not msg.is_rx
                or msg.is_error_frame
                or msg.is_remote_frame
                or msg.is_extended_id
                or msg.arbitration_id != self.can_id
                or len(msg.data) != LENGTHS[code]
                or msg.data[0] != code
            ):
                raise RuntimeError(f"unexpected CAN response for 0x{code:02X}")
            received_ns = time.perf_counter_ns()
            return dict(
                command=code,
                sent_ns=sent_ns,
                send_return_ns=send_return_ns,
                receive_ns=received_ns,
                adapter_timestamp=msg.timestamp,
                rtt_ms=(received_ns - sent_ns) / 1e6,
                data=list(msg.data),
            )
        raise TimeoutError(f"no response for 0x{code:02X}")


def main():
    import can
    from can.interfaces.pcan import PcanBus

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--can-id", type=lambda s: int(s, 0), required=True)
    parser.add_argument("--bitrate", type=int, required=True)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument(
        "--health-every",
        type=int,
        default=50,
        help="refresh health every N position cycles; 0 disables periodic refresh",
    )
    parser.add_argument(
        "--include-current", action="store_true", help="query and log V1.0.6 ROLL/YAW/ROOT1/TIP current codes"
    )
    parser.add_argument("--period-ms", type=float, default=20)
    parser.add_argument("--timeout-ms", type=float, default=50)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--publish-port", type=int, help="publish timestamped diagnostic snapshots to localhost")
    parser.add_argument(
        "--verify-serial", action="store_true", help="cross-check parallel and five per-finger position queries"
    )
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles < 1 or args.period_ms < 1 or args.timeout_ms <= 0 or args.health_every < 0:
        parser.error("positive cycles, period and timeout required")
    if bool(args.contract) != bool(args.calibration):
        parser.error("provide both contract and mapping or neither")
    calibration = read_json(args.calibration) if args.calibration else {}
    mapper = JointCalibration(Contract(args.contract), calibration) if args.contract else None
    groups = FeedbackGroups(args.can_id, max_skew_ms=40)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    rtt, cycle_times, skews, intervals, lateness, ages = [], [], [], [], [], []
    count = 0
    state = "COMPLETE"
    versions, health = {}, {}
    publisher = None
    health_stamp = None
    last = None
    with args.log.open("x", encoding="utf-8") as log:

        def record(kind, **values):
            log.write(json.dumps(dict(type=kind, **values), allow_nan=False) + "\n")
            log.flush()

        record(
            "manifest",
            protocol="L20 V10/V11 V1.0.6",
            channel=args.channel,
            can_id=args.can_id,
            bitrate=args.bitrate,
            period_ms=args.period_ms,
            mode="one_byte_query_only",
            clock="host_perf_counter_ns",
            calibration_id=calibration.get("calibration_id"),
            calibration_status=calibration.get("status"),
        )
        try:
            if args.publish_port:
                import zmq

                publisher = zmq.Context.instance().socket(zmq.PUB)
                publisher.setsockopt(zmq.SNDHWM, 1)
                publisher.setsockopt(zmq.CONFLATE, 1)
                publisher.bind(f"tcp://127.0.0.1:{args.publish_port}")
            with PcanBus(
                channel=args.channel, bitrate=args.bitrate, state=can.BusState.ACTIVE, receive_own_messages=False
            ) as bus:
                reader = ReadOnlyQueryBus(bus, args.can_id, can, args.timeout_ms / 1000)
                for command in VERSION:
                    response = reader.query(command)
                    versions[f"0x{command:02X}"] = response["data"][1:]
                    record("response", **response)
                if versions["0xC3"] != [args.can_id]:
                    raise RuntimeError("hand ID readback differs from specified unicast ID")

                def read_health():
                    nonlocal health_stamp
                    for command in FAULT + TEMPERATURE + (CURRENT if args.include_current else ()):
                        response = reader.query(command)
                        health[f"0x{command:02X}"] = response["data"][1:]
                        record("response", **response)
                    health_stamp = time.perf_counter_ns()
                    record("health", stamp_ns=health_stamp, values=health)
                    if any(health["0x19"][:1] + health["0x1A"] + health["0x1B"] + health["0x1E"]):
                        raise RuntimeError("nonzero active joint fault code")

                read_health()
                if args.verify_serial:
                    parallel = []
                    for command in POSITION:
                        response = reader.query(command)
                        record("response", **response)
                        parallel.extend(response["data"][1:])
                    for finger in range(5):
                        response = reader.query(0x41 + finger)
                        record("response", **response)
                        serial = response["data"][1:]
                        matches = [(5 + finger, 0), (10 + finger, 2), (15 + finger, 5)]
                        if finger == 0:
                            matches.append((0, 1))
                        difference = [abs(parallel[slot] - serial[index]) for slot, index in matches]
                        record(
                            "serial_crosscheck",
                            finger=finger,
                            parallel_slots=[slot for slot, _ in matches],
                            serial_codes=serial,
                            max_code_difference=max(difference),
                        )
                        if max(difference) > 1:
                            raise RuntimeError("parallel and serial position feedback disagree")
                deadline = time.perf_counter_ns()
                for cycle in range(args.cycles):
                    time.sleep(max(0, (deadline - time.perf_counter_ns()) / 1e9))
                    started = time.perf_counter_ns()
                    lateness.append(max(0, started - deadline) / 1e6)
                    snapshot = None
                    for command in POSITION:
                        response = reader.query(command)
                        record("response", **response)
                        rtt.append(response["rtt_ms"])
                        snapshot = groups.receive(args.can_id, response["data"], response["receive_ns"])
                    if snapshot is None:
                        raise RuntimeError("incomplete or excessively skewed position snapshot")
                    if mapper:
                        mapped = mapper.map(snapshot)
                        if mapped is not None:
                            snapshot = mapped
                    skews.append(snapshot["group_skew_ms"])
                    if last is not None:
                        intervals.append((snapshot["stamp_ns"] - last) / 1e6)
                    last = snapshot["stamp_ns"]
                    cycle_times.append((time.perf_counter_ns() - started) / 1e6)
                    count += 1
                    publish_ns = time.perf_counter_ns()
                    ages.append((publish_ns - last) / 1e6)
                    health_age_ms = (publish_ns - health_stamp) / 1e6
                    healthy = 0 <= health_age_ms <= 1200
                    snapshot.update(
                        gui_codes=feedback_to_gui(snapshot["codes"]),
                        fault_status="ok" if healthy else "stale",
                        health_stamp_ns=health_stamp,
                        health_age_ms=health_age_ms,
                        calibration_status=calibration.get("status"),
                        publish_ns=publish_ns,
                        synthetic=False,
                        valid=bool(
                            snapshot["mapped"] and healthy and calibration.get("status") == "measured_validated"
                        ),
                    )
                    record("snapshot", cycle=cycle, fresh_age_ms=ages[-1], **snapshot)
                    if publisher:
                        publisher.send_json(snapshot)
                    if args.health_every and count % args.health_every == 0:
                        read_health()
                    deadline += int(args.period_ms * 1e6)
                    # Avoid bursts of queries if Windows scheduling misses a period.
                    deadline = max(deadline, time.perf_counter_ns())
        except Exception as error:
            state = "FAULT_LATCHED"
            record("fault", reason=str(error), stamp_ns=time.perf_counter_ns())
            print(f"Query stopped: {error}")
        finally:
            if publisher:
                publisher.close(linger=0)
        summary = dict(
            state=state,
            snapshots=count,
            versions=versions,
            health=health,
            position_rtt_ms=stats(rtt),
            cycle_ms=stats(cycle_times),
            group_skew_ms=stats(skews),
            sample_age_ms=stats(ages),
            interval_ms=stats(intervals),
            lateness_ms=stats(lateness),
        )
        record("summary", **summary)
        print(json.dumps(summary, indent=2))
    if state != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
