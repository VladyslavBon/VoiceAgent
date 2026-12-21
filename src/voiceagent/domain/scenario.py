"""Scenario spec: the structured, authoritative facts about one business.

Stable facts (services, prices, durations, hours, address) live here and are rendered
into the agent's instructions verbatim: they are small, change rarely, and must never be
paraphrased or "remembered" by the model. Longer free text (policies, FAQ) goes to the
knowledge base and is retrieved on demand.
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


class Service(BaseModel):
    key: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    duration_min: int = Field(gt=0, le=480)
    price: float | None = Field(default=None, ge=0)  # None = price not published
    notes: str = ""


class OpeningHours(BaseModel):
    open: time
    close: time

    @field_validator("close")
    @classmethod
    def _after_open(cls, v: time, info: object) -> time:
        opened = getattr(info, "data", {}).get("open")
        if opened and v <= opened:
            raise ValueError("close must be after open")
        return v


class Business(BaseModel):
    name: str
    address: str
    phone: str
    timezone: str = "Europe/Kyiv"
    currency: str = "USD"
    # weekday -> hours; a missing weekday means closed
    hours: dict[str, OpeningHours]

    @field_validator("hours")
    @classmethod
    def _known_days(cls, v: dict[str, OpeningHours]) -> dict[str, OpeningHours]:
        unknown = set(v) - set(WEEKDAYS)
        if unknown:
            raise ValueError(f"unknown weekdays: {sorted(unknown)}")
        return v


class ScenarioSpec(BaseModel):
    business: Business
    services: list[Service]
    slot_step_min: int = Field(default=30, gt=0)
    phone_country_code: str = Field(default="+380", pattern=r"^\+[1-9]\d{0,3}$")

    def service(self, key_or_name: str) -> Service | None:
        needle = key_or_name.strip().lower()
        for s in self.services:
            if needle in (s.key, s.name.lower()):
                return s
        for s in self.services:  # loose match: "haircut" -> "Women's haircut" if unique
            if needle in s.name.lower():
                return s
        return None

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.business.timezone)

    def hours_on(self, day: date) -> OpeningHours | None:
        return self.business.hours.get(WEEKDAYS[day.weekday()])

    def candidate_slots(self, day: date, service: Service) -> list[datetime]:
        """All start times on `day` where `service` fits inside opening hours."""
        hours = self.hours_on(day)
        if hours is None:
            return []
        start = datetime.combine(day, hours.open, self.tz)
        last = datetime.combine(day, hours.close, self.tz) - timedelta(minutes=service.duration_min)
        out: list[datetime] = []
        t = start
        while t <= last:
            out.append(t)
            t += timedelta(minutes=self.slot_step_min)
        return out

    def facts_sheet(self, today: date, compact: bool = False) -> str:
        """Plain-text facts for the system prompt. Unknown values are stated as unknown,
        so the model has an explicit 'named gap' instead of a blank to fill in.

        compact: no weekly hours (the 14-day calendar already covers them) and terser
        lines; the stage 11 token experiment."""
        if compact:
            return self._facts_compact(today)
        b = self.business
        lines = [
            f"Business: {b.name}",
            f"Address: {b.address}",
            f"Phone: {b.phone}",
            f"Today is {WEEKDAYS[today.weekday()].title()}, {today.isoformat()} ({b.timezone}).",
            "Opening hours:",
        ]
        for day in WEEKDAYS:
            h = b.hours.get(day)
            hours = f"{h.open:%H:%M}-{h.close:%H:%M}" if h else "closed"
            lines.append(f"  {day.title()}: {hours}")
        # Models are unreliable at date arithmetic ("next Monday"), so give a calendar to
        # pick from instead of asking them to compute.
        lines.append("Calendar (next 14 days):")
        for i in range(14):
            d = today + timedelta(days=i)
            h = self.hours_on(d)
            label = "today" if i == 0 else "tomorrow" if i == 1 else ""
            hours = f"open {h.open:%H:%M}-{h.close:%H:%M}" if h else "closed"
            lines.append(f"  {d:%A} {d.isoformat()}{f' ({label})' if label else ''}: {hours}")
        lines.append(f"Services (prices in {b.currency}):")
        for s in self.services:
            price = f"{s.price:g} {b.currency}" if s.price is not None else "price NOT KNOWN"
            note = f" ({s.notes})" if s.notes else ""
            lines.append(f"  - {s.name} [key: {s.key}]: {s.duration_min} min, {price}{note}")
        return "\n".join(lines)

    def _facts_compact(self, today: date) -> str:
        b = self.business
        lines = [
            f"{b.name}, {b.address}. Phone {b.phone}.",
            f"Today: {today:%A} {today.isoformat()}.",
            "Hours, next 14 days:",
        ]
        for i in range(14):
            d = today + timedelta(days=i)
            h = self.hours_on(d)
            label = " today" if i == 0 else " tomorrow" if i == 1 else ""
            hours = f"{h.open:%H:%M}-{h.close:%H:%M}" if h else "closed"
            lines.append(f"{d.isoformat()} {d:%a}{label}: {hours}")
        lines.append(f"Services ({b.currency}):")
        for s in self.services:
            price = f"{s.price:g}" if s.price is not None else "price NOT KNOWN"
            note = f", {s.notes}" if s.notes else ""
            lines.append(f"{s.key}: {s.name}, {s.duration_min} min, {price}{note}")
        return "\n".join(lines)
