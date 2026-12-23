"""Schedule expression models, validation, and Asia/Taipei recurrence math.

All timestamps normalize to `Asia/Taipei` (fixed UTC+08:00, DST-free). Intervals strictly require
at least one hour (`MIN_INTERVAL_SECONDS`), and monthly/yearly day-of-month values clamp cleanly
to the target month's length.
"""

import re
import json
from typing import Final, Literal, Annotated
import calendar
from datetime import datetime, timedelta

from pydantic import (
    Field,
    BaseModel,
    ConfigDict,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from discordbot.utils.timezone import TAIWAN_TIMEZONE, as_taipei

ScheduleKind = Literal["once", "interval", "calendar"]
IntervalUnit = Literal["hours", "days", "weeks"]
CalendarCadence = Literal["daily", "weekly", "monthly", "yearly"]

MIN_INTERVAL_SECONDS: Final[int] = 3600
# A new schedule's first run is at least this far from the message asking for it.
MIN_FIRST_RUN_LEAD_MINUTES: Final[int] = 30
MAX_SCHEDULE_PROMPT_CHARS: Final[int] = 1000
MAX_ACTIVE_SCHEDULES_PER_USER: Final[int] = 3
MAX_STORED_SCHEDULES_PER_USER: Final[int] = 20
ONCE_CATCHUP_WINDOW_SECONDS: Final[int] = 24 * 3600
ONCE_DELAY_NOTICE_SECONDS: Final[int] = 120

_TIME_OF_DAY_RE: Final[re.Pattern[str]] = re.compile(pattern=r"^([01]\d|2[0-3]):([0-5]\d)$")
_CODE_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    pattern=r"^```(?:json)?\s*(.*?)\s*```$", flags=re.IGNORECASE | re.DOTALL
)
_BARE_ID_RE: Final[re.Pattern[str]] = re.compile(pattern=r"^#?(\d+)$")

_WEEKDAY_ZH: Final[dict[int, str]] = {
    1: "一",
    2: "二",
    3: "三",
    4: "四",
    5: "五",
    6: "六",
    7: "日",
}
_WEEKDAY_EN: Final[dict[int, str]] = {
    1: "Mon",
    2: "Tue",
    3: "Wed",
    4: "Thu",
    5: "Fri",
    6: "Sat",
    7: "Sun",
}
_UNIT_ZH: Final[dict[IntervalUnit, str]] = {"hours": "小時", "days": "天", "weeks": "週"}


def _normalize_taipei_datetime(value: datetime | None) -> datetime | None:
    """Normalizes an optional datetime to `Asia/Taipei`."""
    return as_taipei(dt=value) if value is not None else None


def _clean_prompt(value: str) -> str:
    """Strips and validates a non-empty standalone task prompt within length bounds."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("prompt must not be empty")
    if len(cleaned) > MAX_SCHEDULE_PROMPT_CHARS:
        raise ValueError(f"prompt exceeds {MAX_SCHEDULE_PROMPT_CHARS} characters")
    return cleaned


def _reject_bool_int(value: object, field_name: str, minimum: int = 1) -> int:
    """Rejects booleans, non-integers, and integers below `minimum`."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field_name} must be an integer >= {minimum}")
    return value


class OnceSchedule(BaseModel):
    """One-shot schedule firing once at a specific Asia/Taipei timestamp."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["once"] = Field(default="once", description="Discriminator for one-shot tasks.")
    run_at: datetime = Field(
        ...,
        description="Target execution timestamp (ISO 8601, normalized to Asia/Taipei).",
        examples=["2026-12-21T10:00:00+08:00"],
    )

    @field_validator("run_at")
    @classmethod
    def _validate_run_at(cls, value: datetime) -> datetime:
        """Normalizes `run_at` to Asia/Taipei."""
        return as_taipei(dt=value)


class IntervalSchedule(BaseModel):
    """Fixed-interval recurring schedule with a strict >= 1 hour minimum step."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["interval"] = Field(
        default="interval", description="Discriminator for fixed-interval recurring tasks."
    )
    start_at: datetime | None = Field(
        default=None,
        description=(
            "Optional anchor timestamp in Asia/Taipei; when omitted, defaults to creation time "
            "plus one interval."
        ),
        examples=["2026-12-21T10:00:00+08:00"],
    )
    every_value: int = Field(
        ...,
        ge=1,
        description="Positive integer count of `every_unit` between runs.",
        examples=[1, 6, 2],
    )
    every_unit: IntervalUnit = Field(
        ...,
        description="Interval unit (`hours`, `days`, or `weeks`; shorter units are disallowed).",
        examples=["hours", "days", "weeks"],
    )
    end_at: datetime | None = Field(
        default=None,
        description="Optional inclusive upper bound in Asia/Taipei after which the schedule ends.",
    )
    max_runs: int | None = Field(
        default=None,
        ge=1,
        description="Optional maximum number of executions before the schedule completes.",
    )

    @field_validator("every_value", mode="before")
    @classmethod
    def _validate_every_value(cls, value: object) -> int:
        """Rejects booleans and non-positive counts."""
        return _reject_bool_int(value=value, field_name="every_value", minimum=1)

    @field_validator("max_runs", mode="before")
    @classmethod
    def _validate_max_runs(cls, value: object) -> int | None:
        """Rejects booleans and non-positive run caps when supplied."""
        if value is None:
            return None
        return _reject_bool_int(value=value, field_name="max_runs", minimum=1)

    @field_validator("start_at", "end_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime | None) -> datetime | None:
        """Normalizes optional timestamps to Asia/Taipei."""
        return _normalize_taipei_datetime(value=value)

    @property
    def step(self) -> timedelta:
        """Returns the exact `timedelta` between consecutive runs."""
        if self.every_unit == "hours":
            return timedelta(hours=self.every_value)
        if self.every_unit == "days":
            return timedelta(days=self.every_value)
        return timedelta(weeks=self.every_value)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "IntervalSchedule":
        """Enforces the >= 1 hour minimum step and coherent `start_at` / `end_at` ordering."""
        if self.step.total_seconds() < MIN_INTERVAL_SECONDS:
            raise ValueError("interval must be at least 1 hour")
        if self.start_at is not None and self.end_at is not None and self.end_at < self.start_at:
            raise ValueError("end_at must not be earlier than start_at")
        return self


class CalendarSchedule(BaseModel):
    """Calendar-aligned recurring schedule (daily, weekly, monthly, or yearly in Asia/Taipei)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["calendar"] = Field(
        default="calendar", description="Discriminator for calendar-aligned recurring tasks."
    )
    cadence: CalendarCadence = Field(
        ...,
        description="Calendar recurrence cadence (`daily`, `weekly`, `monthly`, or `yearly`).",
        examples=["daily", "weekly", "monthly", "yearly"],
    )
    time_of_day: str = Field(
        ...,
        description="Wall-clock execution time in `HH:MM` (24-hour Asia/Taipei).",
        examples=["09:00", "21:30"],
    )
    start_at: datetime | None = Field(
        default=None, description="Optional earliest inclusive start timestamp in Asia/Taipei."
    )
    weekdays: list[int] | None = Field(
        default=None,
        description="ISO weekdays (1=Monday .. 7=Sunday); required for `weekly`, omitted otherwise.",
        examples=[[1, 3, 5]],
    )
    day_of_month: int | None = Field(
        default=None,
        ge=1,
        le=31,
        description=(
            "Day of month (1..31), clamped to the target month's length (e.g. 31 -> Feb 28/29); "
            "required for `monthly` and `yearly`."
        ),
        examples=[1, 15, 31],
    )
    month: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="Month number (1..12); required for `yearly`.",
        examples=[1, 2, 12],
    )
    end_at: datetime | None = Field(
        default=None,
        description="Optional inclusive upper bound in Asia/Taipei after which the schedule ends.",
    )
    max_runs: int | None = Field(
        default=None,
        ge=1,
        description="Optional maximum number of executions before the schedule completes.",
    )

    @field_validator("time_of_day")
    @classmethod
    def _validate_time_of_day(cls, value: str) -> str:
        """Validates `HH:MM` 24-hour clock format."""
        cleaned = value.strip()
        if _TIME_OF_DAY_RE.match(string=cleaned) is None:
            raise ValueError("time_of_day must match HH:MM (00:00..23:59)")
        return cleaned

    @field_validator("weekdays", mode="before")
    @classmethod
    def _validate_weekdays(cls, value: object) -> list[int] | None:
        """Validates, deduplicates, and sorts ISO weekday numbers (1..7)."""
        if value is None:
            return None
        if not isinstance(value, list) or not value:
            raise ValueError("weekdays must be a non-empty list of integers in 1..7")
        cleaned: set[int] = set()
        for item in value:
            day = _reject_bool_int(value=item, field_name="weekday", minimum=1)
            if day > 7:
                raise ValueError("weekdays entries must be between 1 and 7")
            cleaned.add(day)
        return sorted(cleaned)

    @field_validator("day_of_month", mode="before")
    @classmethod
    def _validate_day_of_month(cls, value: object) -> int | None:
        """Rejects booleans and out-of-range days."""
        if value is None:
            return None
        day = _reject_bool_int(value=value, field_name="day_of_month", minimum=1)
        if day > 31:
            raise ValueError("day_of_month must be between 1 and 31")
        return day

    @field_validator("month", mode="before")
    @classmethod
    def _validate_month(cls, value: object) -> int | None:
        """Rejects booleans and out-of-range months."""
        if value is None:
            return None
        month_num = _reject_bool_int(value=value, field_name="month", minimum=1)
        if month_num > 12:
            raise ValueError("month must be between 1 and 12")
        return month_num

    @field_validator("max_runs", mode="before")
    @classmethod
    def _validate_max_runs(cls, value: object) -> int | None:
        """Rejects booleans and non-positive run caps when supplied."""
        if value is None:
            return None
        return _reject_bool_int(value=value, field_name="max_runs", minimum=1)

    @field_validator("start_at", "end_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime | None) -> datetime | None:
        """Normalizes optional timestamps to Asia/Taipei."""
        return _normalize_taipei_datetime(value=value)

    @property
    def hour_minute(self) -> tuple[int, int]:
        """Returns parsed `(hour, minute)` integers from `time_of_day`."""
        hour_str, minute_str = self.time_of_day.split(":")
        return int(hour_str), int(minute_str)

    @model_validator(mode="after")
    def _validate_cadence_fields(self) -> "CalendarSchedule":
        """Checks required and forbidden fields for each cadence."""
        if self.start_at is not None and self.end_at is not None and self.end_at < self.start_at:
            raise ValueError("end_at must not be earlier than start_at")
        present = {
            name
            for name, value in (
                ("weekdays", self.weekdays),
                ("day_of_month", self.day_of_month),
                ("month", self.month),
            )
            if value is not None
        }
        required_by_cadence: dict[CalendarCadence, set[str]] = {
            "daily": set(),
            "weekly": {"weekdays"},
            "monthly": {"day_of_month"},
            "yearly": {"month", "day_of_month"},
        }
        expected = required_by_cadence[self.cadence]
        if present != expected:
            raise ValueError(
                f"{self.cadence} cadence requires exactly {sorted(expected) or 'no extra calendar fields'}"
            )
        return self


ScheduleSpec = Annotated[
    OnceSchedule | IntervalSchedule | CalendarSchedule, Field(discriminator="kind")
]
_SCHEDULE_SPEC_ADAPTER: Final[TypeAdapter[ScheduleSpec]] = TypeAdapter(type=ScheduleSpec)


class SetScheduleCreatePayload(BaseModel):
    """Parsed `<set-schedule>` create request carrying a validated `ScheduleSpec` and prompt."""

    model_config = ConfigDict(extra="forbid")

    spec: ScheduleSpec = Field(..., description="Validated schedule timing specification.")
    prompt: str = Field(
        ..., description="Standalone task prompt delivered through the QA reply pipeline when due."
    )


class ResumeSchedulePayload(BaseModel):
    """Parsed `<set-schedule>` resume request targeting one stopped schedule owned by the speaker."""

    model_config = ConfigDict(extra="forbid")

    resume_id: int = Field(
        ...,
        ge=1,
        description="Numeric ID of the caller's stopped schedule to reactivate.",
        examples=[2],
    )

    @field_validator("resume_id", mode="before")
    @classmethod
    def _validate_resume_id(cls, value: object) -> int:
        """Rejects booleans and non-positive schedule IDs."""
        return _reject_bool_int(value=value, field_name="resume_id", minimum=1)


class ScheduleIdPayload(BaseModel):
    """Parsed JSON payload for `<stop-schedule>` or `<remove-schedule>`."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(
        ...,
        ge=1,
        description="Numeric ID of the caller's schedule to stop or remove.",
        examples=[2],
    )

    @field_validator("id", mode="before")
    @classmethod
    def _validate_id(cls, value: object) -> int:
        """Rejects booleans and non-positive schedule IDs."""
        return _reject_bool_int(value=value, field_name="id", minimum=1)


def _strip_code_fence(raw: str) -> str:
    """Strips an optional surrounding markdown code fence from a marker body."""
    cleaned = raw.strip()
    match = _CODE_FENCE_RE.match(string=cleaned)
    return match.group(1).strip() if match is not None else cleaned


def parse_schedule_spec_json(raw_json: str) -> ScheduleSpec:
    """Deserializes a stored `schedule_json` string into a validated `ScheduleSpec`.

    Args:
        raw_json (str): Canonical JSON persisted in `scheduled_task.schedule_json`.
    """
    return _SCHEDULE_SPEC_ADAPTER.validate_json(raw_json)


def parse_set_schedule_payload(raw: str) -> SetScheduleCreatePayload | ResumeSchedulePayload:
    """Parses a `<set-schedule>` body as either a new schedule or a `resume_id` request.

    Args:
        raw (str): Raw text extracted from inside `<set-schedule>...</set-schedule>`.

    Raises:
        ValueError: When the body is not valid JSON or fails schema validation.
    """
    cleaned = _strip_code_fence(raw=raw)
    try:
        parsed = json.loads(s=cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid JSON payload") from exc
    if not isinstance(parsed, dict):
        raise ValueError("payload must be a JSON object")
    if "resume_id" in parsed:
        try:
            return ResumeSchedulePayload.model_validate(obj=parsed)
        except ValidationError as exc:
            raise ValueError(_first_validation_error(exc=exc)) from exc
    if "prompt" not in parsed or not isinstance(parsed["prompt"], str):
        raise ValueError("prompt is required and must be a string")
    prompt = _clean_prompt(value=parsed["prompt"])
    spec_fields = {key: value for key, value in parsed.items() if key != "prompt"}
    try:
        spec = _SCHEDULE_SPEC_ADAPTER.validate_python(spec_fields)
    except ValidationError as exc:
        raise ValueError(_first_validation_error(exc=exc)) from exc
    return SetScheduleCreatePayload(spec=spec, prompt=prompt)


def parse_schedule_id(raw: str) -> int:
    """Parses a `<stop-schedule>` or `<remove-schedule>` body (`{"id": N}` or bare `N` / `#N`).

    Args:
        raw (str): Raw text extracted from inside `<stop-schedule>` or `<remove-schedule>`.

    Raises:
        ValueError: When the body does not identify a positive integer schedule ID.
    """
    cleaned = _strip_code_fence(raw=raw)
    bare = _BARE_ID_RE.match(string=cleaned)
    if bare is not None:
        task_id = int(bare.group(1))
        if task_id < 1:
            raise ValueError("id must be >= 1")
        return task_id
    try:
        parsed = json.loads(s=cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid schedule id") from exc
    if not isinstance(parsed, dict):
        raise ValueError("schedule id payload must be an object or integer")
    try:
        return ScheduleIdPayload.model_validate(obj=parsed).id
    except ValidationError as exc:
        raise ValueError(_first_validation_error(exc=exc)) from exc


def _first_validation_error(exc: ValidationError) -> str:
    """Returns a concise single-line summary of the first Pydantic validation failure."""
    errors = exc.errors()
    if not errors:
        return "invalid schedule payload"
    first = errors[0]
    msg = str(first.get("msg", "invalid schedule payload"))
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, ") :]
    return msg


def _clamped_taipei_datetime(
    year: int, month: int, day_of_month: int, hour: int, minute: int
) -> datetime:
    """Builds a Taipei datetime clamping `day_of_month` to the length of `(year, month)`."""
    last_day = calendar.monthrange(year=year, month=month)[1]
    return datetime(
        year=year,
        month=month,
        day=min(day_of_month, last_day),
        hour=hour,
        minute=minute,
        tzinfo=TAIWAN_TIMEZONE,
    )


def _next_weekly_candidate(
    weekdays: set[int], earliest: datetime, hour: int, minute: int
) -> datetime:
    """Returns the earliest weekly occurrence matching `weekdays` at or after `earliest`."""
    base_date = earliest.date()
    for offset in range(8):
        day = base_date + timedelta(days=offset)
        if day.isoweekday() not in weekdays:
            continue
        candidate = datetime(
            year=day.year,
            month=day.month,
            day=day.day,
            hour=hour,
            minute=minute,
            tzinfo=TAIWAN_TIMEZONE,
        )
        if candidate >= earliest:
            return candidate
    raise RuntimeError("weekly schedule produced no candidate within 8 days")


def _next_calendar_candidate(spec: CalendarSchedule, earliest: datetime) -> datetime:
    """Returns the earliest occurrence of `spec` at or after `earliest` (Asia/Taipei)."""
    hour, minute = spec.hour_minute
    if spec.cadence == "daily":
        candidate = datetime(
            year=earliest.year,
            month=earliest.month,
            day=earliest.day,
            hour=hour,
            minute=minute,
            tzinfo=TAIWAN_TIMEZONE,
        )
        return candidate + timedelta(days=1) if candidate < earliest else candidate

    if spec.cadence == "weekly":
        return _next_weekly_candidate(
            weekdays=set(spec.weekdays or ()), earliest=earliest, hour=hour, minute=minute
        )

    day_of_month = spec.day_of_month or 1
    if spec.cadence == "monthly":
        year, month = earliest.year, earliest.month
        candidate = _clamped_taipei_datetime(
            year=year, month=month, day_of_month=day_of_month, hour=hour, minute=minute
        )
        if candidate < earliest:
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
            candidate = _clamped_taipei_datetime(
                year=year, month=month, day_of_month=day_of_month, hour=hour, minute=minute
            )
        return candidate

    month_num = spec.month or 1
    candidate = _clamped_taipei_datetime(
        year=earliest.year, month=month_num, day_of_month=day_of_month, hour=hour, minute=minute
    )
    if candidate < earliest:
        candidate = _clamped_taipei_datetime(
            year=earliest.year + 1,
            month=month_num,
            day_of_month=day_of_month,
            hour=hour,
            minute=minute,
        )
    return candidate


def compute_next_run(spec: ScheduleSpec, after: datetime) -> datetime | None:
    """Returns the next Asia/Taipei execution time strictly after `after`, or None if exhausted.

    When `start_at` is strictly after `after`, `start_at` itself is eligible (`candidate >= start_at`).
    Never returns a timestamp past `end_at` or `<= after`.

    Args:
        spec (ScheduleSpec): Validated schedule specification.
        after (datetime): Reference instant; returned timestamp is always strictly later.
    """
    after_taipei = as_taipei(dt=after)
    if isinstance(spec, OnceSchedule):
        return spec.run_at if spec.run_at > after_taipei else None

    if isinstance(spec, IntervalSchedule):
        step = spec.step
        if spec.start_at is None:
            candidate = after_taipei + step
        elif spec.start_at > after_taipei:
            candidate = spec.start_at
        else:
            steps = ((after_taipei - spec.start_at) // step) + 1
            candidate = spec.start_at + step * steps
        if spec.end_at is not None and candidate > spec.end_at:
            return None
        return candidate

    earliest = after_taipei + timedelta(microseconds=1)
    if spec.start_at is not None and spec.start_at > earliest:
        earliest = spec.start_at
    candidate = _next_calendar_candidate(spec=spec, earliest=earliest)
    if spec.end_at is not None and candidate > spec.end_at:
        return None
    return candidate


def format_taipei_short(dt: datetime) -> str:
    """Formats `dt` in Asia/Taipei as `YYYY-MM-DD HH:MM`."""
    return as_taipei(dt=dt).strftime("%Y-%m-%d %H:%M")


def format_schedule_human(spec: ScheduleSpec) -> str:
    """Returns a concise Traditional Chinese timing description for Discord status footers."""
    if isinstance(spec, OnceSchedule):
        return f"單次 {format_taipei_short(dt=spec.run_at)}"
    if isinstance(spec, IntervalSchedule):
        return f"每 {spec.every_value} {_UNIT_ZH[spec.every_unit]}"
    if spec.cadence == "daily":
        return f"每日 {spec.time_of_day}"
    if spec.cadence == "weekly":
        days = "、".join(_WEEKDAY_ZH[day] for day in (spec.weekdays or ()))
        return f"每週{days} {spec.time_of_day}"
    if spec.cadence == "monthly":
        return f"每月 {spec.day_of_month} 日 {spec.time_of_day}"
    return f"每年 {spec.month}/{spec.day_of_month} {spec.time_of_day}"


def format_schedule_english(spec: ScheduleSpec) -> str:
    """Returns a concise English timing description for `Current Turn Context`."""
    if isinstance(spec, OnceSchedule):
        return f"once at {as_taipei(dt=spec.run_at).isoformat(timespec='minutes')}"
    if isinstance(spec, IntervalSchedule):
        unit = spec.every_unit[:-1] if spec.every_value == 1 else spec.every_unit
        return f"every {spec.every_value} {unit}"
    if spec.cadence == "daily":
        return f"daily at {spec.time_of_day}"
    if spec.cadence == "weekly":
        days = ",".join(_WEEKDAY_EN[day] for day in (spec.weekdays or ()))
        return f"weekly ({days}) at {spec.time_of_day}"
    if spec.cadence == "monthly":
        return f"monthly on day {spec.day_of_month} at {spec.time_of_day}"
    return f"yearly on {spec.month:02d}-{spec.day_of_month:02d} at {spec.time_of_day}"
