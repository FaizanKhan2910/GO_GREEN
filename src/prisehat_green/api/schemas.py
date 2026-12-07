"""Pydantic API schemas."""

from pydantic import BaseModel, Field


class SiteRequest(BaseModel):
    """Create or update a site from analysis ids."""

    site_id: str | None = None
    analysis_ids: list[str] = Field(min_length=1)
