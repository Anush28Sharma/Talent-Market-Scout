"""Pydantic models. Only `Posting` exists so far; the rest arrive with later milestones."""
from pydantic import BaseModel


class Posting(BaseModel):
    """One Adzuna search result, flattened. `description` is Adzuna's truncated excerpt."""

    id: str
    title: str
    company: str = ""
    location: str = ""
    description: str = ""
    created: str | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    # Adzuna sends "0"/"1" (sometimes an int). Kept as a string; "1" means Adzuna's own estimate.
    salary_is_predicted: str | None = None
    contract_type: str | None = None
    contract_time: str | None = None
    category: str | None = None

    @property
    def salary_disclosed(self) -> bool:
        """True only for employer-stated pay. Predicted salaries never count."""
        if self.salary_is_predicted == "1":
            return False
        return self.salary_min is not None or self.salary_max is not None
