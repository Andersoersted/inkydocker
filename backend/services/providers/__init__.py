"""Pluggable content providers (webpages & smart widgets)."""

from backend.services.providers.webpage import capture_webpage_screenshot
from backend.services.providers.widgets import WIDGET_TYPES, render_widget

__all__ = ["WIDGET_TYPES", "capture_webpage_screenshot", "render_widget"]
