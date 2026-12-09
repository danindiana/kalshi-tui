"""
scheduler.py — UTC-safe SQLite-backed durable job scheduler.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def make_job_id(kind: str, slot: datetime) -> str:
    """Deterministic job ID: 'strategy:20260516T1400' for a 10-min UTC grid slot."""
    return f"{kind}:{_to_utc(slot).strftime('%Y%m%dT%H%M')}"


def next_grid_slot(now: datetime, interval_minutes: int = 10) -> datetime:
    """Return the next whole N-minute boundary in UTC."""
    now_utc = _to_utc(now)
    remainder = now_utc.minute % interval_minutes
    offset = interval_minutes - remainder if remainder else interval_minutes
    return (now_utc + timedelta(minutes=offset)).replace(second=0, microsecond=0)


def current_grid_slot(now: datetime, interval_minutes: int = 10) -> datetime:
    """Return the most recent whole N-minute boundary in UTC."""
    now_utc = _to_utc(now)
    floored = (now_utc.minute // interval_minutes) * interval_minutes
    return now_utc.replace(minute=floored, second=0, microsecond=0)


async def schedule_job(db, job_id: str, run_after: datetime) -> bool:
    """Insert a pending job. Returns True if inserted, False if already exists."""
    import aiosqlite

    try:
        await db.execute(
            "INSERT INTO scheduled_jobs (id, run_after, status) VALUES (?, ?, 'pending')",
            (job_id, _to_utc(run_after).isoformat()),
        )
        await db.commit()
        return True
    except aiosqlite.IntegrityError:
        return False


async def claim_due_job(db) -> str | None:
    """Atomically claim one due pending job."""
    now = datetime.now(timezone.utc).isoformat()
    async with db.execute(
        "SELECT id FROM scheduled_jobs WHERE status='pending' AND run_after <= ? LIMIT 1",
        (now,),
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return None

    job_id = row[0]
    await db.execute(
        "UPDATE scheduled_jobs SET status='running', claimed_at=? WHERE id=? AND status='pending'",
        (now, job_id),
    )
    await db.commit()

    async with db.execute(
        "SELECT status FROM scheduled_jobs WHERE id=?", (job_id,)
    ) as cur:
        check = await cur.fetchone()
    if check and check[0] == "running":
        return job_id
    return None


async def complete_job(db, job_id: str, result: str = "ok") -> None:
    await db.execute(
        "UPDATE scheduled_jobs SET status='done', result=? WHERE id=?",
        (result, job_id),
    )
    await db.commit()


async def fail_job(db, job_id: str, reason: str) -> None:
    await db.execute(
        "UPDATE scheduled_jobs SET status='failed', result=? WHERE id=?",
        (reason[:500], job_id),
    )
    await db.commit()
