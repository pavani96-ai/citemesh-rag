"""A request's database connection is closed before its answer streams."""

from collections.abc import Iterator

from fastapi.dependencies.models import Dependant

from app.api.routes import router
from app.db.connection import get_db


def _database_dependencies(dependant: Dependant) -> Iterator[Dependant]:
    """Yield every use of get_db under a route, however deeply nested."""
    for child in dependant.dependencies:
        if child.call is get_db:
            yield child
        yield from _database_dependencies(child)


def test_no_route_holds_its_connection_while_the_answer_streams() -> None:
    """FastAPI otherwise keeps a yield dependency open until the whole response is sent."""
    scopes = {
        dependency.scope for route in router.routes
        for dependency in _database_dependencies(route.dependant)
    }
    assert scopes == {"function"}
