import re

from fastapi import HTTPException, Request, status
from passlib.context import CryptContext


password_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
CLINICAL_ROLES = {"admin", "clinician"}


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return password_context.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    return password_context.verify(password, password_hash)


def sanitize_text(value: str | None) -> str:
    """Normalize whitespace and strip ASCII control characters from user text."""
    if not value:
        return ""
    without_controls = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", value)
    return re.sub(r"\s+", " ", without_controls).strip()


def get_session_user(request: Request) -> dict[str, str] | None:
    """Return the authenticated user and role from the signed session cookie, if present."""
    username = request.session.get("admin")
    role = request.session.get("role")
    if not username:
        return None
    return {"username": str(username), "role": str(role or "")}


def require_admin_api(request: Request) -> str:
    """FastAPI dependency enforcing an authenticated admin session for administrative APIs."""
    user = get_session_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    if user["role"] != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin authorization required",
        )
    return user["username"]


def require_clinical_staff_api(request: Request) -> dict[str, str]:
    """FastAPI dependency allowing authenticated admin or clinician staff for OPD clinical APIs."""
    user = get_session_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    if user["role"] not in CLINICAL_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Clinical staff authorization required",
        )
    return user
