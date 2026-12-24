"""REST API blueprints."""

from backend.api.auth import auth_bp
from backend.api.content import content_bp
from backend.api.devices import devices_bp
from backend.api.immich import immich_bp
from backend.api.schedules import schedules_bp
from backend.api.settings import settings_bp

__all__ = ["auth_bp", "content_bp", "devices_bp", "immich_bp", "schedules_bp", "settings_bp"]
