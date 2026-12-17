# Nextcloud

[Pages](https://knuckles-team.github.io/nextcloud-agent/) | [Canopy](https://knuckles-team.github.io/architecture/#repo=nextcloud-agent) | [Organization](https://knuckles-team.github.io/)

[![PyPI](https://img.shields.io/pypi/v/nextcloud-agent)](https://pypi.org/project/nextcloud-agent/) [![License](https://img.shields.io/pypi/l/nextcloud-agent)](LICENSE) [![CI](https://github.com/Knuckles-Team/nextcloud-agent/actions/workflows/connector.yml/badge.svg)](https://github.com/Knuckles-Team/nextcloud-agent/actions/workflows/connector.yml)

Work in your Nextcloud: files and shares, notes, calendars, contacts, Deck boards, Talk chats and, with admin rights, users, groups and apps.

## What you can ask

- Find the files named budget in my Nextcloud and share the newest one with a link that expires in a week.
- What is on my calendar next week, and add a meeting on Friday at 10:00?
- Move the card Fix login from To do to Done on the Website board.

## Use it through Arbora

```bash
arbora plugin install --harness <harness>
```

`<harness>` is one of `claude-code`, `opencode`, `codex`, `grok`. Then ask your harness to find the tools: `find(intent="Nextcloud tools")`. Arbora serves this connector as the fleet server `nextcloud-agent`.

If `find` does not list the tools, the connector is not enabled in your Arbora yet. Ask the operator of your Arbora to enable `nextcloud-agent`, or start it yourself as below.

Without Arbora, install the package and start the server yourself:

```bash
pip install nextcloud-agent
NEXTCLOUD_URL=https://cloud.example.com NEXTCLOUD_USERNAME=alice NEXTCLOUD_PASSWORD=xxxxx-xxxxx-xxxxx-xxxxx-xxxxx nextcloud-agent --transport stdio
```

## Example

Lists the files and folders in the account's top folder; nothing is changed.

```python
act(
    op="fleet.call",
    params={
        "server": "nextcloud-agent",
        "tool": "nextcloud_list_files",
        "arguments": {},
    },
)
```

## Tools by purpose

89 tools; 36 only read and change nothing. The last column names every tool that changes or removes data.

| Purpose | What you can do | Tools that change or remove data |
|---|---|---|
| Files and folders | List, search, read, write, copy, move and delete files and folders and read their properties. | `nextcloud_copy_item`, `nextcloud_create_folder`, `nextcloud_delete_item`, `nextcloud_move_item`, `nextcloud_write_file` |
| Versions and trash | List and restore older versions of a file and list and restore items from the trash bin. | `nextcloud_restore_trash_item`, `nextcloud_restore_version` |
| Sharing | Share a file or folder with a person or by public link, and read, change or revoke shares. | `nextcloud_create_share`, `nextcloud_delete_share`, `nextcloud_update_share` |
| Office documents | Create a new document from a template and open one for editing. | `nextcloud_create_document`, `nextcloud_open_document` |
| Notes | List, read, create, change and delete notes. | `nextcloud_create_note`, `nextcloud_delete_note`, `nextcloud_update_note` |
| Calendars and tasks | List calendars, create and delete them, and list, read, create, change and delete events and tasks. | `nextcloud_create_calendar`, `nextcloud_create_event`, `nextcloud_create_task`, `nextcloud_delete_calendar`, `nextcloud_delete_calendar_object`, `nextcloud_update_event`, `nextcloud_update_task` |
| Contacts | List address books and list, read, create, change and delete contacts. | `nextcloud_create_contact`, `nextcloud_delete_contact`, `nextcloud_update_contact` |
| Deck boards | List, read, create and delete boards, stacks and cards, move cards between stacks and assign people to them. | `nextcloud_assign_card_user`, `nextcloud_create_board`, `nextcloud_create_card`, `nextcloud_create_stack`, `nextcloud_delete_board`, `nextcloud_delete_card`, `nextcloud_delete_stack`, `nextcloud_move_card`, `nextcloud_update_card` |
| Talk conversations | List, create, rename and delete conversations, manage their participants and read, send and delete chat messages. | `nextcloud_add_participant`, `nextcloud_create_conversation`, `nextcloud_delete_conversation`, `nextcloud_delete_message`, `nextcloud_remove_participant`, `nextcloud_rename_conversation`, `nextcloud_send_message` |
| Your account | Read the connected account, its storage quota, its notifications and the activity stream, and dismiss notifications. | `nextcloud_dismiss_notification` |
| Users and groups | List, read, create, change, enable, disable and delete accounts and groups, and manage group membership. | `nextcloud_add_user_to_group`, `nextcloud_create_group`, `nextcloud_create_user`, `nextcloud_delete_group`, `nextcloud_delete_user`, `nextcloud_disable_user`, `nextcloud_enable_user`, `nextcloud_remove_user_from_group`, `nextcloud_update_user` |
| Apps | List installed apps, read one and enable or disable it. | `nextcloud_disable_app`, `nextcloud_enable_app` |

## Settings

| Setting | Required | What it does |
|---|---|---|
| `NEXTCLOUD_URL` | yes | The address of your Nextcloud server. |
| `NEXTCLOUD_USERNAME` | yes | The account the connector acts as. |
| `NEXTCLOUD_PASSWORD` | yes | An app password of that account. |
| `NEXTCLOUD_ALLOWED_PRIVATE_HOSTS` | no | Comma-separated hosts on your own network that may be reached over plain http. |

Transport, port, TLS profile and telemetry settings that every connector shares come from the SDK (`SCION_*` and `MCP_*`; see the scion-sdk documentation). Secrets are never written to logs.

## Development

```bash
scripts/bootstrap.sh
uv run pytest
```

Architecture and the full environment-variable reference are in [`docs/`](docs/).

## License

MIT. See [LICENSE](LICENSE).
