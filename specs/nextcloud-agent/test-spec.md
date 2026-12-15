# CONN-NEXTCLOUD-AGENT — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `CONN-NEXTCLOUD-AGENT-R001` | `tests/test_files_webdav.py::test_file_methods_route_through_sdk_webdav_backend` | Every file request passes through the SDK client, and a listing keeps the three Nextcloud fields. |
| T-002 | `CONN-NEXTCLOUD-AGENT-R002` | `tests/test_files_webdav.py::test_backend_uses_files_root_and_private_host_setting` | The base URL ends with the files root, and a private host refuses unless listed. |
| T-003 | `CONN-NEXTCLOUD-AGENT-R003` | `tests/test_files_webdav.py::test_sdk_pin_carries_storage_backend` | The backend class imports. |
| T-004 | `CONN-NEXTCLOUD-AGENT-R004` | `tests/test_business_surface.py::test_versions_search_and_trash_use_the_dav_endpoints` | versions sort newest first, restore targets `restore/target`, the search body carries the name and MIME filters. |
| T-005 | `CONN-NEXTCLOUD-AGENT-R005` | `tests/test_business_surface.py::test_shares_cover_public_links_and_internal_grants` | a public link returns its URL, an internal share without `share_with` refuses, `sendMail` is false by default. |
| T-006 | `CONN-NEXTCLOUD-AGENT-R006` | `tests/test_business_surface.py::test_event_invites_stay_drafts_unless_asked` | a new event is written with `If-None-Match: *`, attendees carry `SCHEDULE-AGENT=CLIENT`, and `send_invitations` removes it. |
| T-007 | `CONN-NEXTCLOUD-AGENT-R007` | `tests/test_business_surface.py::test_tasks_are_vtodos_and_complete_with_etag` | completing a task writes `STATUS:COMPLETED` with `If-Match`. |
| T-008 | `CONN-NEXTCLOUD-AGENT-R008` | `tests/test_business_surface.py::test_contacts_round_trip_as_vcards` | the created vCard carries the fields; a delete outside the address books refuses. |
| T-009 | `CONN-NEXTCLOUD-AGENT-R009` | `tests/test_business_surface.py::test_talk_conversations_and_messages` | a group conversation posts `roomType` 2, a message returns its id, an invalid token refuses. |
| T-010 | `CONN-NEXTCLOUD-AGENT-R010` | `tests/test_business_surface.py::test_deck_move_uses_the_target_stack_route` | a move calls `/stacks/{target}/cards/{id}/reorder`. |
| T-011 | `CONN-NEXTCLOUD-AGENT-R011` | `tests/test_business_surface.py::test_notes_crud_uses_the_notes_api` | create returns the note; an empty update refuses. |
| T-012 | `CONN-NEXTCLOUD-AGENT-R012` | `tests/test_business_surface.py::test_activity_not_modified_reads_as_empty` | A 304 answer from the activity API reads as an empty list. |
| T-013 | `CONN-NEXTCLOUD-AGENT-R013` | `tests/test_business_surface.py::test_admin_creates_users_into_groups` | a user without password or email refuses; groups post as `groups[]`; an id with `/` refuses. |
| T-014 | `CONN-NEXTCLOUD-AGENT-R014` | `tests/test_business_surface.py::test_office_documents_open_in_the_matching_editor` | a `.docx` opens through richdocuments, a `.md` through Text. |
| T-015 | `CONN-NEXTCLOUD-AGENT-R015` | `tests/test_business_surface.py::test_every_operation_is_its_own_typed_tool` | the business tools are listed, none takes `action`, no duplicate alias remains. |

## Negative and boundary cases

A document type declaration in a listing refuses. A write with `overwrite` false onto an existing file returns the conflict error.

## Quality and release proof

Run `uv run pytest tests` and `pre-commit run --all-files` from the repository root. A planned test is added by the code change that lands the row.

Live proof against the deployed instance (2026-11-06) is recorded in the operations validation ledger; each row's operation ran create, verify and delete on `zz-validation-20261106` objects.

## Row test entries

- `CONN-NEXTCLOUD-AGENT-R004.1`: `tests/test_business_surface.py::test_file_checksums_read_through_propfind` — the `Depth: 1` PROPFIND answer parses into one record per file with its checksums keyed by lower-case algorithm; folders are skipped and a file without stored checksums reads an empty map.
- `CONN-NEXTCLOUD-AGENT-R006.1`: `tests/test_business_surface.py::test_event_records_carry_categories` — a queried event reads its CATEGORIES as trimmed strings, an event without the property reads an empty list, and a task row is unchanged.
- `CONN-NEXTCLOUD-AGENT-R008.1`: `tests/test_business_surface.py::test_contact_emails_read_per_card` — one record per contact with emails, TYPE parameters read lower-cased, contacts without an email are skipped.
- `CONN-NEXTCLOUD-AGENT-R016`: `tests/test_scion_0_17.py::test_the_scion_sdk_0_17_line_is_served` — parses pyproject.toml, asserts every scion-sdk requirement holds >=0.17.1,<0.18, reads uv.lock for a resolved 0.17.x scion-sdk, and imports the SDK RefusalError the served refusals ride on.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-NEXTCLOUD-AGENT-R004.1` | n/a: the shared path guard refuses an invalid remote path before the request | n/a: the read needs only the configured account | n/a: the read is one request with no shared state | n/a: the listing parses whole or the request fails | n/a: the read is pure and replays identically | n/a: one PROPFIND per call | n/a: the read rides the configured account credential | `CONN-NEXTCLOUD-AGENT-R004.1` (the read is additive; a rollback removes the method and the row) |
| `CONN-NEXTCLOUD-AGENT-R006.1` | n/a: the parser reads a property the server already sent | n/a: no dependency beyond the icalendar parse the listing already runs | n/a: parsing one object is pure | n/a: an unparsable calendar reads `parse_error` as before, categories only when the property is there | n/a: the field is derived from the same iCalendar text | n/a: no extra request | n/a: the read rides the configured account credential | `CONN-NEXTCLOUD-AGENT-R006.1` (the field is additive; a rollback drops it and the row) |
| `CONN-NEXTCLOUD-AGENT-R008.1` | n/a: the shared addressbook-query guard refuses a URL outside the account's address books | n/a: the read needs only the configured account | n/a: the read is one REPORT with no shared state | n/a: the listing parses whole or the request fails | n/a: the read is pure and replays identically | n/a: one REPORT per call | `CONN-NEXTCLOUD-AGENT-R008.1` (raw addresses stay out of properties; the person key is the tenant-keyed HMAC the graph stores) | `CONN-NEXTCLOUD-AGENT-R008.1` (the read is additive; a rollback removes the method and the row) |
| `CONN-NEXTCLOUD-AGENT-R016` | n/a: the row reads a manifest and a lock, it takes no input | n/a: the dependency set is fixed by pyproject.toml | n/a: resolution is single-threaded at build time | n/a: the manifest and the lock resolve whole or not at all | n/a: reading them is a pure read | n/a: no I/O beyond the local files | n/a: the row holds no credential | `CONN-NEXTCLOUD-AGENT-R016` (the bound test fails when a pin leaves the 0.17 line or the lock resolves another line) |
