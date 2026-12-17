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

## Success Criteria

- **SC-001**: `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001`.
- **SC-002**: The served Turtle declares none of the listed core terms. Rows: `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006`.

## Assumptions

- The `nextcloud-agent` package keeps the entry point and module layout named in the rows.
- The shared SDK supplies the transport, authentication, retry and certification helpers the rows reuse.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001` | plan.md Production caller chain | T-001 | tests/test_default_content_surfaces.py::test_default_content_surfaces |
| FR-002 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006` | plan.md Production caller chain | T-006 | tests/test_ontology_extends_core.py::test_pack_declares_no_core_term |

## Cross-connector use cases

The shopping-list tasks this connector serves join the recipe items other fleet connectors serve through the shared item key of the `shopping-item-link` contract.

### CQ-1 Which recipe items does a shopping-list task need?

- Join keys: the shared item key node `linkkey:shopping-item-link:item:<name>` that the task and the recipe ingredient both carry.
- OWL: the task and the ingredient reach the key through `hasLinkKey`; the engine derives `listsItem` from the shared key.
- SHACL: every shopping-list task carries at most one `hasLinkKey` edge per named item; an ambiguous name carries none.
- UQL: SELECT ?task ?item WHERE { ?task listsItem ?item }.

### CQ-2 Which shopping-list tasks name an item no recipe covers?

- Join keys: the shared item key node of the task, compared with the item key nodes of the recipe ingredients.
- OWL: a task whose key node no recipe ingredient shares has no `listsItem` edge.
- SHACL: every task without a `listsItem` edge is reported as not connected, never dropped.
- UQL: SELECT ?task WHERE { ?task a nextcloud:Task . FILTER NOT EXISTS { ?task listsItem ?item } }.

### CQ-3 Which shopping-list tasks wait for a person to confirm their item?

- Join keys: the candidate item keys the connector reported for an ambiguous task summary.
- OWL: an ambiguous summary carries no key node; its candidates are a suggestion, and a confirmation becomes an approved edge.
- SHACL: no task carries a key and a suggestion for the same item at once.
- UQL: SELECT ?task WHERE { ?task nextcloud:hasItemSuggestion ?candidate }.
