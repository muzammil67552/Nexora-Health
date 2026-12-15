import csv
import logging

from sqlmodel import Session, select

from app.config import BASE_DIR, get_settings
from app.models.entities import AdminUser, Medicine
from app.utils.security import hash_password


logger = logging.getLogger(__name__)


def seed_initial_data(session: Session) -> None:
    """Seed initial admin account (when configured via env) and medicine catalog."""
    settings = get_settings()
    admin_username = settings.default_admin_username.strip()
    admin_password = settings.default_admin_password.strip()

    if admin_username and admin_password:
        existing_admin = session.exec(
            select(AdminUser).where(AdminUser.username == admin_username)
        ).first()
        if not existing_admin:
            session.add(
                AdminUser(
                    username=admin_username,
                    password_hash=hash_password(admin_password),
                )
            )
            logger.info("Seeded configured initial admin account.")
    else:
        any_admin = session.exec(select(AdminUser.id)).first()
        if not any_admin:
            logger.warning(
                "No AdminUser exists in database and DEFAULT_ADMIN_USERNAME/PASSWORD are not configured."
            )

    if not session.exec(select(Medicine.id)).first():
        medicine_path = BASE_DIR / "datasets" / "medicine.csv"
        if medicine_path.exists():
            with medicine_path.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    session.add(
                        Medicine(
                            disease=row["disease"],
                            name=row["medicine"],
                            dosage=row["dosage"],
                            precautions=row["precautions"],
                            diet=row["diet"],
                        )
                    )
    session.commit()
