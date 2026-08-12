import re


_ROUND_RANGE_PATTERN = re.compile(r"^(\d+)\s*-\s*(\d+)$")


def resolve_tacc_evaluation_enabled(hp):
    """Resolve the strict boolean switch for per-round TACC evaluation."""
    key = "evaluate_tacc_after_each_round"
    if key not in hp:
        return True
    configured_value = hp[key]
    if not isinstance(configured_value, bool):
        raise ValueError(
            "evaluate_tacc_after_each_round must be a JSON boolean"
        )
    return configured_value


def resolve_tacc_evaluation_rounds(hp):
    """Normalize the optional inclusive TACC evaluation round range."""
    key = "tacc_evaluation_rounds"
    if key not in hp:
        return None
    configured_value = hp[key]
    if not isinstance(configured_value, str):
        raise ValueError(
            'tacc_evaluation_rounds must be a range such as "3-4"'
        )
    range_match = _ROUND_RANGE_PATTERN.fullmatch(
        configured_value.strip()
    )
    if range_match is None:
        raise ValueError(
            'tacc_evaluation_rounds must be a range such as "3-4"'
        )
    start_round, end_round = map(int, range_match.groups())
    if start_round < 1:
        raise ValueError(
            "tacc_evaluation_rounds must start at round 1 or later"
        )
    if start_round > end_round:
        raise ValueError(
            "tacc_evaluation_rounds range start must not exceed its end"
        )
    return f"{start_round}-{end_round}"


def is_tacc_evaluation_round(schedule, communication_round):
    """Return whether a one-based round is inside the configured range."""
    communication_round = int(communication_round)
    if communication_round < 1:
        raise ValueError("communication_round must be at least 1")
    if schedule is None:
        return True
    range_match = _ROUND_RANGE_PATTERN.fullmatch(schedule)
    if range_match is None:
        raise ValueError("Invalid normalized TACC evaluation range")
    start_round, end_round = map(int, range_match.groups())
    return start_round <= communication_round <= end_round


def tacc_evaluation_skip_reason(enabled, schedule, communication_round):
    """Explain why TACC is skipped, or return an empty string."""
    if not enabled:
        return "evaluate_tacc_after_each_round_disabled"
    if not is_tacc_evaluation_round(schedule, communication_round):
        return "round_outside_tacc_evaluation_rounds"
    return ""


def evaluate_tacc_after_round(
    server,
    enabled,
    schedule=None,
    communication_round=1,
):
    """Evaluate test accuracy only when the per-round switch is enabled."""
    if tacc_evaluation_skip_reason(
        enabled,
        schedule,
        communication_round,
    ):
        return None
    return server.evaluate_ensemble()
