from typing import Annotated

from fastapi import Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.config import settings
from researchiq.database.session import get_db
from researchiq.models import User
from researchiq.services.users import get_or_create_dev_user

DbSession = Annotated[AsyncSession, Depends(get_db)]


async def get_current_user(db: DbSession) -> User:
    """Development stand-in. Real authentication replaces only this function."""
    if settings.environment != "development":
        raise HTTPException(status_code=501, detail="Authentication is not configured.")
    return await get_or_create_dev_user(db)


CurrentUser = Annotated[User, Depends(get_current_user)]
