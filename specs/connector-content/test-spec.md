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
| T-007 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008` | `tests/test_agent_rows.py` | The prompt `asset_publisher` has exactly one row and the row names only tools the prompt holds. |
| T-008 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009` | `tests/test_agent_rows.py` | The prompt `file_steward` has exactly one row and the row names only tools the prompt holds. |
| T-009 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010` | `tests/test_agent_rows.py` | The prompt `office_coordinator` has exactly one row and the row names only tools the prompt holds. |
| T-010 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R011` | `tests/test_agent_rows.py` | The prompt `operator` has exactly one row and the row names only tools the prompt holds. |
| T-011 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R012` | `tests/test_agent_rows.py` | The prompt `project_coordinator` has exactly one row and the row names only tools the prompt holds. |
| T-012 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R013` | `tests/test_agent_rows.py` | The prompt `workspace_admin` has exactly one row and the row names only tools the prompt holds. |
| T-013 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R014` | `tests/test_connector_declaration.py::test_the_declaration_names_only_what_the_connector_serves` | Test: every named tool and parameter is served. |
| T-014 | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R015` | `tests/test_tool_effects.py::test_every_served_tool_states_read_only_destructive_or_an_effect` | Test: builds the real server and asserts every tool states its effect. |

## Negative and boundary cases

Each proving test above includes the refusal or error case that its row names. A vendor outage or an unauthorised call must return the SDK typed error.

## Quality and release proof

Run `uv run pytest tests` and `pre-commit run --all-files` from the repository root. A planned test is added by the code change that lands the row.

## Row test entries

- `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007`: `tests/test_surface_aggregator.py::test_the_served_surface_is_byte_identical` (planned): the served surface reads byte-identical through the declaration module alone and through the aggregator's reachable modules.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007` | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007` (a malformed aggregator re-export refuses at the reader, naming the module and the line). | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007` (the reader follows the aggregator's in-package imports; without the reachable modules it reads nothing rather than a partial surface). | n/a: the audit reads the package offline and holds no shared state. | n/a: the audit reads every reachable module in one run and reports all gaps at once. | n/a: the read is deterministic over the package content. | n/a: the read sets no limit and walks the package only. | n/a: the audit reads the package and holds no credentials. | n/a: the re-export is a module shape inside the package; a rollback restores the single-module declaration file. |
| `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008` | n/a: the declaration is authored code | n/a: it needs only the SDK | n/a: read once at start | n/a: built whole | n/a: deterministic | n/a: bounded | n/a: it gates certification only | n/a: older SDKs never import the module |
| `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R015` | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R015` (a served tool that states no effect fails the proving test) | n/a: the row declares a static table; it holds no runtime state | n/a: the row declares a static table; it holds no runtime state | n/a: the declaration and the served tools are read together by the proving test | n/a: reading a declaration is repeatable | n/a: the row sets no limit | `CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R015` (the effect declaration is what the caller's approval rules read) | n/a: removing the row restores the prior declaration |
