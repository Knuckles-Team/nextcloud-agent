# CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001` | `tests/test_default_content_surfaces.py::test_default_content_surfaces` (planned) | `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. |
| T-002 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R002` | `tests/test_content_surface.py::test_ontology_rolls_up_to_core_without_imports` | The ontology rolls up to core. |
| T-003 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R003` | `tests/test_content_surface.py::test_prompts_are_agent_definitions_over_real_tools_and_skills` | Each prompt is an agent definition. |
| T-004 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R004` | `tests/test_content_surface.py::test_skills_name_only_served_tools` | A skill per domain plus the asset-publishing workflow. |
| T-005 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R005` | `tests/test_content_surface.py::test_contracts_cover_every_tool_prompt_and_skill` | Every served tool is a contract step with result fields; every prompt and skill is linked; every location's read tool is served. |
| T-006 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006` | `tests/test_ontology_extends_core.py::test_pack_declares_no_core_term` | The served Turtle declares none of the listed core terms. |

## Negative and boundary cases

Each proving test above includes the refusal or error case that its row names. A vendor outage or an unauthorised call must return the SDK typed error.

## Quality and release proof

Run `uv run pytest tests` and `pre-commit run --all-files` from the repository root. A planned test is added by the code change that lands the row.

## Row test entries

- `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007`: `tests/test_surface_aggregator.py::test_the_served_surface_is_byte_identical` (planned): the served surface reads byte-identical through the declaration module alone and through the aggregator's reachable modules.
- `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008`: `tests/test_link_emission.py::test_a_file_mints_the_shared_media_key_through_the_contract` runs the real declaration through the SDK sync runner over recorded records and asserts the relationship, the key node and its contract-normalized key; `test_the_checksum_source_declares_the_media_peer_edge` asserts the declared edge and `test_an_unusable_checksum_is_refused_for_that_edge_not_the_run` asserts the per-edge refusal with the run completed.
- `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009`: `tests/test_link_emission.py::test_an_event_mints_the_shared_process_key_through_the_contract` runs the real declaration through the SDK sync runner over recorded records and asserts the `loadsProcess` relationships, the key nodes and their contract-normalized keys; `test_the_event_source_declares_the_process_reference_edge` asserts the declared edge and fan-out and `test_a_non_process_category_is_refused_for_that_edge_not_the_run` asserts the per-edge refusal with the run completed.
- `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010`: `tests/test_link_emission.py::test_a_contact_mints_the_shared_person_key_through_the_contract` runs the real declaration through the SDK sync runner over recorded records under the tenant key and asserts the relationships, the key nodes and their contract-normalized keys; `test_the_contact_source_declares_the_person_peer_edge` asserts the declared edge and fan-out and `test_an_unusable_address_is_refused_for_that_edge_not_the_run` asserts the per-edge refusal with the run completed.
- `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008`, `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009`, `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010`: `tests/test_link_emission.py::test_the_served_resources_declaration_carries_the_edges_end_to_end` reads the served `connector://resources` back through the SDK declaration model and asserts the three edges end to end.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007` | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007` (a malformed aggregator re-export refuses at the reader, naming the module and the line). | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007` (the reader follows the aggregator's in-package imports; without the reachable modules it reads nothing rather than a partial surface). | n/a: the audit reads the package offline and holds no shared state. | n/a: the audit reads every reachable module in one run and reports all gaps at once. | n/a: the read is deterministic over the package content. | n/a: the read sets no limit and walks the package only. | n/a: the audit reads the package and holds no credentials. | n/a: the re-export is a module shape inside the package; a rollback restores the single-module declaration file. |
| `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008` | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008` (a checksum that is no usable key is refused for that edge, the run completes). | n/a: the key is read from the record already fetched. | n/a: the key node id is a pure function of the contract and the key. | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008` (the other records and edges of the batch are kept). | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008` (a replay mints the same key node id). | n/a: no call beyond the existing source sync. | n/a: no credential is added; the edge reads the record the existing tool returns. | n/a: the contract ships with the pinned SDK line, a hard cutover. |
| `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009` | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009` (a category that is no usable process key is refused for that edge, the run completes). | n/a: the key is read from the record already fetched. | n/a: the key node id is a pure function of the contract and the key. | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009` (the other records and edges of the batch are kept). | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009` (a replay mints the same key node id). | n/a: no call beyond the existing source sync. | n/a: no credential is added; the edge reads the record the existing tool returns. | n/a: the contract ships with the pinned SDK line, a hard cutover. |
| `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010` | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010` (an address that is no usable key is refused for that edge, the run completes). | n/a: the key is read from the record already fetched; the tenant key is the deployment's, never the connector's. | n/a: the key node id is a pure function of the contract and the key. | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010` (the other records and edges of the batch are kept). | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010` (a replay mints the same key node id). | n/a: no call beyond the existing source sync. | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010` (no tenant pseudonymization key configured: every address refuses that edge; no raw address is stored as a property). | n/a: the contract ships with the pinned SDK line, a hard cutover. |
