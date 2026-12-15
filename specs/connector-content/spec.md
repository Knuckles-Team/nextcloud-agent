# CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT — The connector serves its packaged content

Owner: nextcloud-agent. Cross-repo IDs: `SCION-CONNECTOR-CONTROL-R071`, `SCION-CONNECTOR-CONTROL-R073`.

## Purpose and user stories

The `nextcloud-mcp` server serves its packaged skills, prompts and ontology to any client, with no wiring of its own.

## Delivery mapping

Component: nextcloud-agent connector
Part: conn.business.nextcloud-agent — nextcloud-agent

Code: ../../nextcloud_agent/__init__.py

## Why a new spec

Searched `specs/` of `nextcloud-agent` with `git grep` for the terms of this spec. No other spec of this repository owns the capability, so this spec owns it.

## User Scenarios & Testing

### User Story 1 - Default content (Priority: P1)

The fleet operator and the engine rely on this behaviour of `nextcloud-agent`: `pyproject.toml` declares `nextcloud-mcp` as the single `scion_sdk.connector` entry point. It is proven independently of the other stories.

**Acceptance Scenarios**:

1. **Given** the `nextcloud-agent` connector built from the default branch, **When** `tests/test_default_content_surfaces.py::test_default_content_surfaces` runs, **Then** `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt.

### User Story 2 - The pack extends only the core ontology (Priority: P1)

The fleet operator and the engine rely on this behaviour of ``: its pack adds terms under the core ontology and declares no second copy of a core term. It is proven independently of the other stories.

**Acceptance Scenarios**:

1. **Given** the `` connector built from the default branch, **When** `tests/test_ontology_extends_core.py::test_pack_declares_no_core_term` runs, **Then** the served Turtle declares none of the listed core terms.

### Edge Cases

- The vendor service is unreachable or rejects the credential: the connector returns the SDK typed error and never a partial result.
- An argument outside the documented inputs is refused with the SDK typed refusal and causes no effect on the vendor service.

## Requirements

- **FR-001**: Default content. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001`.
- **FR-002**: The pack extends only the core ontology. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006`.
- **FR-003**: File records join the media-library link. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008`.
- **FR-004**: Calendar events reference the process definitions they load. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009`.
- **FR-005**: Contact cards join the identity-alias link. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010`.

## Success Criteria

- **SC-001**: `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001`.
- **SC-002**: The served Turtle declares none of the listed core terms. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006`.
- **SC-003**: A file with a stored SHA-256 checksum carries one `hasLinkKey` to `linkkey:media-library-link:media:<digest>`, minted by the contract normalizer; an unusable digest refuses that one edge and the run completes. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008`.
- **SC-004**: Each process category of an event carries one `loadsProcess` to `linkkey:process-instance-link:process:<definition>`; a non-key category refuses that one edge and the run completes. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009`.
- **SC-005**: Each contact email mints one `hasLinkKey` to `linkkey:identity-alias-links:person:<keyed digest>`; no raw address is stored as a property; an unusable address refuses that one edge and the run completes. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010`.

## Assumptions

- The `nextcloud-agent` package keeps the entry point and module layout named in the rows.
- The shared SDK supplies the transport, authentication, retry and certification helpers the rows reuse.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001` | plan.md Production caller chain | T-001 | tests/test_default_content_surfaces.py::test_default_content_surfaces |
| FR-002 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006` | plan.md Production caller chain | T-006 | tests/test_ontology_extends_core.py::test_pack_declares_no_core_term |
| FR-003 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008` | plan.md Production caller chain | T-008 | tests/test_link_emission.py::test_a_file_mints_the_shared_media_key_through_the_contract |
| FR-004 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009` | plan.md Production caller chain | T-009 | tests/test_link_emission.py::test_an_event_mints_the_shared_process_key_through_the_contract |
| FR-005 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010` | plan.md Production caller chain | T-010 | tests/test_link_emission.py::test_a_contact_mints_the_shared_person_key_through_the_contract |

## Cross-connector use cases

Nextcloud file checksums, calendar events and contact emails join the records other fleet connectors serve through the shared media key of the media-library link, the shared process key of the process-instance link and the shared person key of the identity-alias link. Each competency question joins them with the classes of at least two other fleet connectors.

### CQ-1 Which Nextcloud files are the same media item as a Jellyfin or immich library item?

- Join keys: media:{sha256} from the file's stored SHA-256 checksum, lower-case (contract media-library-link); jellyfin-mcp, immich-api, hdhomerun-mcp, owncast-agent, rom-manager, audiobookshelf-mcp and media-downloader carry the same key from their media checksums
- OWL: File hasLinkKey LinkKey; the derived property sameMediaItem joins every file to the media items that share the key node
- SHACL: every file record carries at most one hasLinkKey whose key starts with media: and holds a 64-hex SHA-256
- UQL: SELECT ?f ?m WHERE { ?f core:sameMediaItem ?m . ?f a :File }

### CQ-2 Which process definitions do Nextcloud calendar events load, and which events does a camunda process run?

- Join keys: process:{definition} from the event category, lower-case (contract process-instance-link); camunda-mcp and archimate-mcp anchor the same key on their process definitions, leanix-agent and microsoft-agent reference it
- OWL: CalendarEvent loadsProcess LinkKey; ProcessDefinition hasLinkKey LinkKey; the derived property loadsProcess is a property chain over hasLinkKey and loadsProcess
- SHACL: a reference edge of an event emits loadsProcess, never hasLinkKey, and its key starts with process:
- UQL: SELECT ?e ?p WHERE { ?e core:loadsProcess ?p . ?p a :ProcessDefinition }

### CQ-3 Which Nextcloud contacts are the same person as a Microsoft user or a GitHub author?

- Join keys: person:{digest} from each lower-case contact email, keyed with the tenant pseudonymization key (contract identity-alias-links); microsoft-agent users, github-agent persons, keycloak-agent users and immich-api person records carry the same key from their mail address
- OWL: ContactCard hasLinkKey LinkKey; Person hasLinkKey LinkKey; aliasOf entails owl:sameAs over the shared key node
- SHACL: a contact with no email carries no hasLinkKey, and no key holds the address itself
- UQL: SELECT ?c ?u WHERE { ?c core:aliasOf ?u . ?u a :Person }
