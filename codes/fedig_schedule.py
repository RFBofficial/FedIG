import math
import re
from collections.abc import Mapping


_ROUND_RANGE_PATTERN = re.compile(r"^(\d+)\s*-\s*(\d+)$")


def _parse_fedig_active_rounds_value(raw_value):
    """Normalize a FedIG activation schedule.

    None means all rounds. An integer N preserves the legacy meaning of
    rounds 1..N. A string such as "3-4" means rounds 3..4, inclusively.
    """
    if raw_value is None:
        return None

    if isinstance(raw_value, str):
        normalized_value = raw_value.strip().lower()
        if normalized_value in {"", "none", "null", "all"}:
            return None

        range_match = _ROUND_RANGE_PATTERN.fullmatch(normalized_value)
        if range_match:
            start_round, end_round = map(int, range_match.groups())
            if start_round > end_round:
                raise ValueError(
                    "fedig_active_rounds range start must not exceed "
                    "its end"
                )
            return f"{start_round}-{end_round}"

        try:
            raw_value = int(normalized_value)
        except ValueError as exc:
            raise ValueError(
                "fedig_active_rounds must be a non-negative integer, "
                'an inclusive range such as "3-4", or null'
            ) from exc

    if isinstance(raw_value, bool):
        raise ValueError(
            "fedig_active_rounds must not be a boolean"
        )

    try:
        active_rounds = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "fedig_active_rounds must be a non-negative integer, "
            'an inclusive range such as "3-4", or null'
        ) from exc

    if active_rounds < 0:
        raise ValueError(
            "fedig_active_rounds must be a non-negative integer, "
            'an inclusive range such as "3-4", or null'
        )
    return active_rounds


def resolve_fedig_active_rounds(hp):
    """Resolve the FedIG activation schedule setting."""
    return _parse_fedig_active_rounds_value(
        hp.get("fedig_active_rounds")
    )


def is_fedig_active_round(schedule, communication_round):
    """Return whether FedIG is active in a one-based round."""
    communication_round = int(communication_round)
    if communication_round < 1:
        raise ValueError("communication_round must be at least 1")
    if schedule is None:
        return True
    if isinstance(schedule, str):
        range_match = _ROUND_RANGE_PATTERN.fullmatch(schedule.strip())
        if range_match is None:
            raise ValueError(
                "Invalid normalized FedIG round range"
            )
        start_round, end_round = map(int, range_match.groups())
        return start_round <= communication_round <= end_round
    return communication_round <= int(schedule)


def has_any_fedig_active_round(schedule):
    """Return whether a schedule can activate in one-based training rounds."""
    if schedule is None:
        return True
    if isinstance(schedule, str):
        range_match = _ROUND_RANGE_PATTERN.fullmatch(schedule.strip())
        if range_match is None:
            raise ValueError(
                "Invalid normalized FedIG round range"
            )
        _, end_round = map(int, range_match.groups())
        return end_round >= 1
    return int(schedule) >= 1


def _parse_threshold_value(value, parameter_name):
    if isinstance(value, bool):
        raise ValueError(f"{parameter_name} must be a finite number")
    try:
        parsed_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{parameter_name} must be a finite number"
        ) from exc
    if not math.isfinite(parsed_value):
        raise ValueError(f"{parameter_name} must be a finite number")
    return parsed_value


def resolve_fedig_threshold_schedule(hp):
    """Validate and normalize per-round FedIG threshold overrides."""
    raw_schedule = hp.get("fedig_threshold_schedule")
    if raw_schedule is None:
        return []
    if not isinstance(raw_schedule, Mapping):
        raise ValueError(
            "fedig_threshold_schedule must be a mapping from inclusive "
            "round ranges to threshold settings"
        )

    required_parameters = {
        "bilevel_stop_threshold",
        "detection_threshold",
    }
    rules = []
    for raw_range, raw_settings in raw_schedule.items():
        range_match = _ROUND_RANGE_PATTERN.fullmatch(
            str(raw_range).strip()
        )
        if range_match is None:
            raise ValueError(
                "fedig_threshold_schedule keys must be inclusive round "
                'ranges such as "3-4"'
            )
        start_round, end_round = map(int, range_match.groups())
        if start_round < 1:
            raise ValueError(
                "fedig_threshold_schedule ranges must start at round 1 "
                "or later"
            )
        if start_round > end_round:
            raise ValueError(
                "fedig_threshold_schedule range start must not exceed "
                "its end"
            )
        if not isinstance(raw_settings, Mapping):
            raise ValueError(
                f"fedig_threshold_schedule[{raw_range!r}] must be a "
                "mapping"
            )
        missing_parameters = required_parameters.difference(raw_settings)
        extra_parameters = set(raw_settings).difference(required_parameters)
        if missing_parameters:
            raise ValueError(
                f"fedig_threshold_schedule[{raw_range!r}] is missing: "
                + ", ".join(sorted(missing_parameters))
            )
        if extra_parameters:
            raise ValueError(
                f"fedig_threshold_schedule[{raw_range!r}] has unsupported "
                "settings: "
                + ", ".join(sorted(extra_parameters))
            )

        normalized_range = f"{start_round}-{end_round}"
        rules.append({
            "rounds": normalized_range,
            "start_round": start_round,
            "end_round": end_round,
            "bilevel_stop_threshold": _parse_threshold_value(
                raw_settings["bilevel_stop_threshold"],
                "bilevel_stop_threshold",
            ),
            "detection_threshold": _parse_threshold_value(
                raw_settings["detection_threshold"],
                "detection_threshold",
            ),
        })

    rules.sort(key=lambda rule: (rule["start_round"], rule["end_round"]))
    for previous_rule, current_rule in zip(rules, rules[1:]):
        if current_rule["start_round"] <= previous_rule["end_round"]:
            raise ValueError(
                "fedig_threshold_schedule ranges must not overlap: "
                f"{previous_rule['rounds']} and {current_rule['rounds']}"
            )
    return rules


def resolve_fedig_thresholds_for_round(
    schedule,
    communication_round,
    default_bilevel_stop_threshold,
    default_detection_threshold,
):
    """Resolve effective thresholds and the matching range for one round."""
    communication_round = int(communication_round)
    if communication_round < 1:
        raise ValueError("communication_round must be at least 1")

    resolved = {
        "bilevel_stop_threshold": _parse_threshold_value(
            default_bilevel_stop_threshold,
            "bilevel_stop_threshold",
        ),
        "detection_threshold": _parse_threshold_value(
            default_detection_threshold,
            "detection_threshold",
        ),
        "matched_range": None,
    }
    for rule in schedule:
        if (
            rule["start_round"]
            <= communication_round
            <= rule["end_round"]
        ):
            resolved.update({
                "bilevel_stop_threshold": rule[
                    "bilevel_stop_threshold"
                ],
                "detection_threshold": rule["detection_threshold"],
                "matched_range": rule["rounds"],
            })
            break
    return resolved
