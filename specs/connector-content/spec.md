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
- **FR-003**: Marketing Asset Publisher agent. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008`.
- **FR-004**: Nextcloud File Steward agent. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009`.
- **FR-005**: Office Coordinator agent. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010`.
- **FR-006**: Nextcloud Operator agent. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R011`.
- **FR-007**: Project Coordinator agent. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R012`.
- **FR-008**: Workspace Administrator agent. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R013`.

## Success Criteria

- **SC-001**: `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001`.
- **SC-002**: The served Turtle declares none of the listed core terms. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006`.
- **SC-003**: The prompt `asset_publisher` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008`.
- **SC-004**: The prompt `file_steward` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009`.
- **SC-005**: The prompt `office_coordinator` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010`.
- **SC-006**: The prompt `operator` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R011`.
- **SC-007**: The prompt `project_coordinator` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R012`.
- **SC-008**: The prompt `workspace_admin` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R013`.

## Assumptions

- The `nextcloud-agent` package keeps the entry point and module layout named in the rows.
- The shared SDK supplies the transport, authentication, retry and certification helpers the rows reuse.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001` | plan.md Production caller chain | T-001 | tests/test_default_content_surfaces.py::test_default_content_surfaces |
| FR-002 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006` | plan.md Production caller chain | T-006 | tests/test_ontology_extends_core.py::test_pack_declares_no_core_term |
| FR-003 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008` | [plan.md](plan.md) | T-007 | [test-spec.md](test-spec.md) |
| FR-004 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009` | [plan.md](plan.md) | T-008 | [test-spec.md](test-spec.md) |
| FR-005 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010` | [plan.md](plan.md) | T-009 | [test-spec.md](test-spec.md) |
| FR-006 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R011` | [plan.md](plan.md) | T-010 | [test-spec.md](test-spec.md) |
| FR-007 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R012` | [plan.md](plan.md) | T-011 | [test-spec.md](test-spec.md) |
| FR-008 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R013` | [plan.md](plan.md) | T-012 | [test-spec.md](test-spec.md) |
