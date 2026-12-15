import logging

from sqlmodel import Session

from app.models.entities import AuditEvent


logger = logging.getLogger(__name__)


def record_audit_event(
    session: Session,
    *,
    actor_username: str,
    actor_role: str,
    action: str,
    resource_type: str,
    resource_id: str | int | None = None,
    outcome: str = "success",
) -> None:
    """Persist a non-PII audit event without breaking the primary request on audit failure."""
    try:
        event = AuditEvent(
            actor_username=actor_username,
            actor_role=actor_role,
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id is not None else None,
            outcome=outcome,
        )
        session.add(event)
        session.commit()
    except Exception:
        session.rollback()
        logger.warning("Failed to record audit event action=%s resource_type=%s", action, resource_type)
