"""Production entry: only the commercial UI and quick three-model method."""
from .app import create_app

app = create_app(commercial_only=True)
