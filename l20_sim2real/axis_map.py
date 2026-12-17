"""Explicit 16-active-axis mapping for LinkerHand L20 V11 left hand.

The mapping is the intersection of three audited sources:

* the manufacturer V1.0.6 protocol (parallel groups 0x01/0x02/0x03/0x06 and
  per-finger serial frames 0x41..0x45 with fields yaw, roll, root1, reserve,
  reserve, tip);
* the existing provisional calibration JSON's feedback slots and contract
  active-joint names;
* the verified parallel/serial position cross-check.

No new axis correspondence is inferred here. The only thing this module adds is
the serial write field and target-safety envelope for each already-mapped axis.
"""

from __future__ import annotations

from pathlib import Path

ACTIVE_AXES = (
    "thumb_cmc_yaw",
    "thumb_cmc_roll",
    "thumb_cmc_pitch",
    "thumb_mcp",
    "index_mcp_roll",
    "index_mcp_pitch",
    "index_pip",
    "middle_mcp_roll",
    "middle_mcp_pitch",
    "middle_pip",
    "ring_mcp_roll",
    "ring_mcp_pitch",
    "ring_pip",
    "pinky_mcp_roll",
    "pinky_mcp_pitch",
    "pinky_pip",
)

# Parallel feedback groups in protocol order.
POSITION_GROUPS = (0x01, 0x02, 0x03, 0x06)
GROUP_NAMES = ("ROLL_POS", "YAW_POS", "ROOT1_POS", "TIP_POS")
FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
FINGER_COMMANDS = (0x41, 0x42, 0x43, 0x44, 0x45)

# Serial frame payload after the command byte contains the yaw, roll, root1,
# reserve, reserve and tip fields, in that order.
# Per the V1.0.6 protocol, four-finger roll is a reserved field.
SERIAL_FIELDS = ("yaw", "roll", "root1", "reserve0", "reserve1", "tip")

ACTIVE_SLOTS = (0, *range(5, 20))

# Verified open baseline windows (inclusive) observed on this left V11 hand on
# 2026-12-17: flexion axes are near their upper/open code, four-finger yaw axes
# sit around code 100. The tool refuses to write if the hand is not in this
# verified open region; this is a conservative experiment gate, not a vendor
# limit.
OPEN_BASELINE_WINDOWS = {
    "mcp_roll": (80, 120),
    "near_upper_open": (235, 255),
}

# Conservative target bounds for this initial microstep campaign. Together with
# the 1..12 count limit they keep every motion near the verified open pose.
TARGET_BOUNDS = {
    "mcp_roll": (0, 255),
    "near_upper_open": (200, 255),
}


def _spec(finger_index, serial_index, slot, category):
    return dict(
        finger=FINGER_NAMES[finger_index],
        finger_index=finger_index,
        finger_command=FINGER_COMMANDS[finger_index],
        serial_index=serial_index,
        serial_field=SERIAL_FIELDS[serial_index],
        slot=slot,
        position_group=POSITION_GROUPS[slot // 5],
        position_group_index=slot // 5,
        group_index=slot % 5,
        baseline_window=OPEN_BASELINE_WINDOWS[category],
        target_bounds=TARGET_BOUNDS[category],
        category=category,
    )


AXIS_SPECS = {
    "thumb_cmc_yaw": _spec(0, 1, 0, "near_upper_open"),
    "thumb_cmc_roll": _spec(0, 0, 5, "near_upper_open"),
    "thumb_cmc_pitch": _spec(0, 2, 10, "near_upper_open"),
    "thumb_mcp": _spec(0, 5, 15, "near_upper_open"),
    "index_mcp_roll": _spec(1, 0, 6, "mcp_roll"),
    "index_mcp_pitch": _spec(1, 2, 11, "near_upper_open"),
    "index_pip": _spec(1, 5, 16, "near_upper_open"),
    "middle_mcp_roll": _spec(2, 0, 7, "mcp_roll"),
    "middle_mcp_pitch": _spec(2, 2, 12, "near_upper_open"),
    "middle_pip": _spec(2, 5, 17, "near_upper_open"),
    "ring_mcp_roll": _spec(3, 0, 8, "mcp_roll"),
    "ring_mcp_pitch": _spec(3, 2, 13, "near_upper_open"),
    "ring_pip": _spec(3, 5, 18, "near_upper_open"),
    "pinky_mcp_roll": _spec(4, 0, 9, "mcp_roll"),
    "pinky_mcp_pitch": _spec(4, 2, 14, "near_upper_open"),
    "pinky_pip": _spec(4, 5, 19, "near_upper_open"),
}

assert set(AXIS_SPECS) == set(ACTIVE_AXES)
assert sorted(s["slot"] for s in AXIS_SPECS.values()) == list(ACTIVE_SLOTS)


def serial_targets(axis: str) -> tuple[int, int, int]:
    """Return (finger_command, serial_byte_index, feedback_slot)."""
    s = AXIS_SPECS[axis]
    return s["finger_command"], s["serial_index"], s["slot"]


def build_serial_payload(axis: str, serial_baseline, target_code: int):
    """Build a 0x41..0x45 serial frame changing only the target byte.

    ``serial_baseline`` is the six-byte payload returned by a read query for the
    same finger (not including the command byte). All other bytes are preserved
    exactly, so step and restore frames differ only in the selected field.
    """
    if axis not in AXIS_SPECS:
        raise ValueError(f"unknown active axis: {axis}")
    if len(serial_baseline) != 6:
        raise ValueError("serial baseline must contain six bytes")
    serial_baseline = [int(v) for v in serial_baseline]
    if any(not 0 <= v <= 255 for v in serial_baseline):
        raise ValueError("serial baseline bytes must be 0..255")
    if not isinstance(target_code, int) or not 0 <= target_code <= 255:
        raise ValueError("target code must be an integer 0..255")
    spec = AXIS_SPECS[axis]
    payload = list(serial_baseline)
    payload[spec["serial_index"]] = target_code
    return bytes([spec["finger_command"], *payload])


def build_finger_target_payload(finger_index: int, target_codes20):
    """Build a serial frame setting every active field of one finger.

    Used only for controlled restoration to the verified open baseline. The
    remaining serial fields (four-finger roll and reserved bytes) are zero as
    required by the protocol.
    """
    if not 0 <= finger_index < 5:
        raise ValueError("finger index must be 0..4")
    if len(target_codes20) != 20:
        raise ValueError("twenty feedback slots required")
    payload = [0] * 6
    for axis, spec in AXIS_SPECS.items():
        if spec["finger_index"] == finger_index:
            code = target_codes20[spec["slot"]]
            if not isinstance(code, int) or not 0 <= code <= 255:
                raise ValueError(f"invalid target code for {axis}")
            payload[spec["serial_index"]] = code
    return bytes([FINGER_COMMANDS[finger_index], *payload])


def active_temperatures(groups):
    """Map four temperature group payloads (each 5 bytes) to active axes."""
    if len(groups) != 4 or any(len(g) != 5 for g in groups):
        raise ValueError("expected four five-byte temperature groups")
    result = {}
    for axis, spec in AXIS_SPECS.items():
        result[axis] = int(groups[spec["position_group_index"]][spec["group_index"]])
    return result


def crosscheck_serial(axis: str, serial_payload, feedback_codes, tolerance=1):
    """Compare the serial readback for the active fields with parallel slots."""
    spec = AXIS_SPECS[axis]
    if len(serial_payload) != 6 or len(feedback_codes) != 20:
        raise ValueError("serial six bytes and twenty feedback slots required")
    finger_index = spec["finger_index"]
    checks = []
    serial_fields = [(0, 5 + finger_index, "yaw")]
    if finger_index == 0:
        serial_fields.append((1, 0, "roll"))
    serial_fields.extend([(2, 10 + finger_index, "root1"), (5, 15 + finger_index, "tip")])
    for serial_index, slot, field in serial_fields:
        difference = abs(int(serial_payload[serial_index]) - int(feedback_codes[slot]))
        checks.append(
            dict(
                field=field,
                serial_index=serial_index,
                slot=slot,
                serial_code=int(serial_payload[serial_index]),
                parallel_code=int(feedback_codes[slot]),
                difference=difference,
            )
        )
    return dict(
        axis=axis,
        checks=checks,
        max_difference=max(c["difference"] for c in checks),
        ok=max(c["difference"] for c in checks) <= tolerance,
    )


def load_calibration(path):
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_calibration_slots(calibration):
    """Cross-check the explicit mapping against the provisional calibration."""
    axes = calibration["axes"]
    mismatches = {}
    for axis, spec in AXIS_SPECS.items():
        if axis not in axes:
            mismatches[axis] = "missing from calibration"
        elif int(axes[axis]["slot"]) != spec["slot"]:
            mismatches[axis] = f"calibration slot {axes[axis]['slot']} != mapping slot {spec['slot']}"
    if set(axes) != set(AXIS_SPECS):
        mismatches["_axis_set"] = sorted(set(axes) ^ set(AXIS_SPECS))
    if mismatches:
        raise ValueError(f"calibration/mapping mismatch: {mismatches}")
    return True
