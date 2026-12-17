"""What Nextcloud provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
The ``PROFILE`` block is what the README and the connector page are rendered from.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
    DashboardCard,
)

from scion_sdk.manifest.connector_profile import (
    ConnectorProfile,
    ProfileExample,
    ProfilePurpose,
    ProfileSetting,
)

PROFILE = ConnectorProfile(
    sentence=(
        "Work in your Nextcloud: files and shares, notes, calendars, contacts, Deck boards, "
        "Talk chats and, with admin rights, users, groups and apps."
    ),
    asks=(
        "Find the files named budget in my Nextcloud and share the newest one with a link that expires in a week.",
        "What is on my calendar next week, and add a meeting on Friday at 10:00?",
        "Move the card Fix login from To do to Done on the Website board.",
    ),
    example=ProfileExample(
        tool="nextcloud_list_files",
        arguments={},
        text="Lists the files and folders in the account's top folder; nothing is changed.",
    ),
    purposes=(
        ProfilePurpose(
            purpose="Files and folders",
            can_do="List, search, read, write, copy, move and delete files and folders and read their properties.",
            tools=(
                "nextcloud_list_files",
                "nextcloud_search_files",
                "nextcloud_read_file",
                "nextcloud_write_file",
                "nextcloud_create_folder",
                "nextcloud_copy_item",
                "nextcloud_move_item",
                "nextcloud_delete_item",
                "nextcloud_get_properties",
            ),
        ),
        ProfilePurpose(
            purpose="Versions and trash",
            can_do="List and restore older versions of a file and list and restore items from the trash bin.",
            tools=("nextcloud_list_versions", "nextcloud_restore_version", "nextcloud_list_trash", "nextcloud_restore_trash_item"),
        ),
        ProfilePurpose(
            purpose="Sharing",
            can_do="Share a file or folder with a person or by public link, and read, change or revoke shares.",
            tools=("nextcloud_*_share", "nextcloud_list_shares"),
        ),
        ProfilePurpose(
            purpose="Office documents",
            can_do="Create a new document from a template and open one for editing.",
            tools=("nextcloud_create_document", "nextcloud_open_document", "nextcloud_list_document_templates"),
        ),
        ProfilePurpose(
            purpose="Notes",
            can_do="List, read, create, change and delete notes.",
            tools=("nextcloud_*_note", "nextcloud_list_notes"),
        ),
        ProfilePurpose(
            purpose="Calendars and tasks",
            can_do="List calendars, create and delete them, and list, read, create, change and delete events and tasks.",
            tools=(
                "nextcloud_list_calendars",
                "nextcloud_create_calendar",
                "nextcloud_delete_calendar",
                "nextcloud_get_calendar_object",
                "nextcloud_delete_calendar_object",
                "nextcloud_list_events",
                "nextcloud_create_event",
                "nextcloud_update_event",
                "nextcloud_list_tasks",
                "nextcloud_create_task",
                "nextcloud_update_task",
            ),
        ),
        ProfilePurpose(
            purpose="Contacts",
            can_do="List address books and list, read, create, change and delete contacts.",
            tools=("nextcloud_list_address_books", "nextcloud_*_contact", "nextcloud_list_contacts"),
        ),
        ProfilePurpose(
            purpose="Deck boards",
            can_do="List, read, create and delete boards, stacks and cards, move cards between stacks and assign people to them.",
            tools=("nextcloud_*_board", "nextcloud_list_boards", "nextcloud_*_stack", "nextcloud_list_stacks", "nextcloud_*_card", "nextcloud_assign_card_user"),
        ),
        ProfilePurpose(
            purpose="Talk conversations",
            can_do="List, create, rename and delete conversations, manage their participants and read, send and delete chat messages.",
            tools=(
                "nextcloud_*_conversation",
                "nextcloud_list_conversations",
                "nextcloud_*_participant",
                "nextcloud_list_participants",
                "nextcloud_*_message",
                "nextcloud_list_messages",
            ),
        ),
        ProfilePurpose(
            purpose="Your account",
            can_do="Read the connected account, its storage quota, its notifications and the activity stream, and dismiss notifications.",
            tools=(
                "nextcloud_get_user_info",
                "nextcloud_get_user_quota",
                "nextcloud_list_notifications",
                "nextcloud_dismiss_notification",
                "nextcloud_list_activities",
            ),
        ),
        ProfilePurpose(
            purpose="Users and groups",
            can_do="List, read, create, change, enable, disable and delete accounts and groups, and manage group membership.",
            tools=(
                "nextcloud_get_user",
                "nextcloud_list_users",
                "nextcloud_create_user",
                "nextcloud_update_user",
                "nextcloud_enable_user",
                "nextcloud_disable_user",
                "nextcloud_delete_user",
                "nextcloud_*_group",
                "nextcloud_list_groups",
                "nextcloud_list_group_members",
                "nextcloud_add_user_to_group",
                "nextcloud_remove_user_from_group",
            ),
        ),
        ProfilePurpose(
            purpose="Apps",
            can_do="List installed apps, read one and enable or disable it.",
            tools=("nextcloud_*_app", "nextcloud_list_apps"),
        ),
    ),
    settings=(
        ProfileSetting(
            name="NEXTCLOUD_URL",
            required=True,
            meaning="The address of your Nextcloud server.",
            example="https://cloud.example.com",
        ),
        ProfileSetting(
            name="NEXTCLOUD_USERNAME",
            required=True,
            meaning="The account the connector acts as.",
            example="alice",
        ),
        ProfileSetting(
            name="NEXTCLOUD_PASSWORD",
            required=True,
            meaning="An app password of that account.",
            example="xxxxx-xxxxx-xxxxx-xxxxx-xxxxx",
        ),
        ProfileSetting(
            name="NEXTCLOUD_ALLOWED_PRIVATE_HOSTS",
            required=False,
            meaning="Comma-separated hosts on your own network that may be reached over plain http.",
        ),
    ),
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
    profile=PROFILE,
)
