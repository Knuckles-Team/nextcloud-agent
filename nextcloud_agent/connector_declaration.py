"""What Nextcloud provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
    DashboardCard,
)

DECLARATION = ConnectorDeclaration(
    title="Nextcloud",
    capabilities=(
        CapabilityClaim(id="calendar", tool="nextcloud_list_calendars"),
        CapabilityClaim(id="docs", tool="nextcloud_get_note"),
        CapabilityClaim(id="drive", tool="nextcloud_read_file"),
        CapabilityClaim(id="files", tool="nextcloud_read_file"),
    ),
    dashboard=DashboardCard(widget_type="nextcloud", name="Nextcloud", category="Productivity", icon="cloud", env_prefix="NEXTCLOUD"),
)
