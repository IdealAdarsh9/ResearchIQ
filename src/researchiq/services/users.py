from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.models import User

DEV_EMAIL = "dev@researchiq.local"


async def get_or_create_dev_user(db: AsyncSession) -> User:
    # ON CONFLICT makes this safe when two first requests arrive together.
    await db.execute(
        insert(User)
        .values(email=DEV_EMAIL, full_name="Development User")
        .on_conflict_do_nothing(index_elements=[User.email])
    )
    await db.commit()
    result = await db.execute(select(User).where(User.email == DEV_EMAIL))
    return result.scalar_one()
