"""Calendar selection and deadlines for the start-time-only display planner."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from sqlalchemy.orm import selectinload

from backend.extensions import db
from backend.models.schedule import SchedulePlan, ScheduleRule
from backend.services.time_blocks import TimeBlock, blocks_overlap
from backend.services.time_helpers import get_timezone

DAY = timedelta(days=1)


def overlaps_advanced(rule: ScheduleRule, block: TimeBlock) -> bool:
    """Reserve a single start for a still, or the whole rotation for an album."""
    plan = rule.plan
    if not plan.weekdays and block["first_date"] > plan.first_date:
        return False
    window = rule.time_block
    if not rule.interval_minutes:
        end = (_minutes(window["start"]) + 1) % 1440
        window = {**window, "end": f"{end // 60:02}:{end % 60:02}"}
    elif window["end"] == "00:00" and plan.weekdays:
        # The final album may carry over to the next morning on adjacent days.
        morning = plan.rules[0].time_block["start"]
        days = [d for d in plan.weekdays if (d - 1) % 7 in plan.weekdays]
        if morning != "00:00" and days and blocks_overlap(
            {**window, "start": "00:00", "end": morning, "days": days}, block
        ):
            return True
    return blocks_overlap(window, block)


class Calendar:
    def __init__(self, device_id: int):
        self.plans = list(db.session.scalars(
            db.select(SchedulePlan).filter_by(device_id=device_id)
            .options(selectinload(SchedulePlan.rules))
            .order_by(SchedulePlan.id.desc())
        ))
        self.dates = {date.fromisoformat(p.first_date): p for p in self.plans if not p.weekdays}
        self.weekly = [p for p in self.plans if p.weekdays]

    def usual(self, day: date) -> SchedulePlan | None:
        return next((p for p in self.weekly
                     if day.weekday() in p.weekdays and day.isoformat() >= p.first_date), None)

    def on(self, day: date) -> SchedulePlan | None:
        return self.dates.get(day) or self.usual(day)

    def _openings(self, plan: SchedulePlan, earliest: date):
        """One upcoming opening per weekday is sufficient, plus yesterday for overnight."""
        first = date.fromisoformat(plan.first_date)
        if not plan.weekdays:
            if earliest - DAY <= first and self.on(first) is plan:
                yield first
            return
        if self.on(earliest - DAY) is plan:
            yield earliest - DAY
        begin = max(first, earliest)
        dates = []
        for weekday in plan.weekdays:
            day = begin + DAY * ((weekday - begin.weekday()) % 7)
            while day in self.dates:
                day += 7 * DAY
            # A newer weekly plan for this weekday supersedes it permanently.
            if self.usual(day) is plan:
                dates.append(day)
                if day == earliest:
                    following = day + 7 * DAY
                    while following in self.dates:
                        following += 7 * DAY
                    if self.usual(following) is plan:
                        dates.append(following)
        yield from sorted(dates)

    def window(self, rule: ScheduleRule, day: date) -> tuple[datetime, datetime]:
        block = rule.time_block
        start = datetime.combine(day, time.fromisoformat(block["start"]), get_timezone())
        end = datetime.combine(day, time.fromisoformat(block["end"]), get_timezone())
        if end <= start:
            end += DAY
            # A repeated plan can rotate overnight. A one-day exception must
            # never start new sends on a different date.
            if self.on(day + DAY) is rule.plan:
                end = end.replace(hour=0, minute=0) + timedelta(
                    minutes=_minutes(rule.plan.rules[0].time_block["start"])
                )
        return start, end

    def current(self, rule: ScheduleRule, due: datetime, now: datetime) -> bool:
        for day in (due.date() - DAY, due.date()):
            if self.on(day) is rule.plan:
                opening, closing = self.window(rule, day)
                if opening <= due <= now < closing:
                    return True
        return False

    def next_run(self, rule: ScheduleRule, earliest: datetime) -> datetime | None:
        for day in self._openings(rule.plan, earliest.date()):
            start, end = self.window(rule, day)
            if earliest <= start:
                return start
            if not rule.interval_minutes or earliest >= end:
                continue
            step = timedelta(minutes=rule.interval_minutes)
            n, rest = divmod(earliest - start, step)
            run = start + step * (n + bool(rest))
            if run < end:
                return run
        return None

    def advance(self, rule: ScheduleRule, earliest: datetime) -> None:
        run = self.next_run(rule, earliest)
        rule.enabled = run is not None
        if run:
            rule.next_run_at = run.isoformat()


def _minutes(clock: str) -> int:
    value = time.fromisoformat(clock)
    return value.hour * 60 + value.minute
