# Contract — the process-instance-link reference emitted by nextcloud-agent

Provider: scion-sdk SCION-SOURCE-INGEST-R926.11
Consumer: nextcloud-agent CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009

## Wire shape

A `CalendarEvent` record carries one `loadsProcess` relationship — the relationship the contract's `reference` role emits — to the shared key node `linkkey:process-instance-link:<key>`, one per category of the record field `categories` that is a process key. The key is `process:<definition key>` lower-case, minted by the contract's own normalizer, so every connector that names the contract reaches the same node. The key node is an entity of type `LinkKey` with the properties `contract` and `key`.

## Refusal codes

`LINK_KEY_INVALID`: the category value is no usable process key. The refusal is per edge: the record keeps its other edges, the batch is submitted and the run completes, with the refusal counted and sampled in the sync report. `LINK_CONTRACT_UNKNOWN` and `LINK_ROLE_CLASS_MISMATCH` are declaration errors of the connector and fail at load, before any sync.

## Authoritative types

The contract entry, its key function and its role and class lists are authoritative in scion-sdk (`scion_sdk.links`, `SCION-SOURCE-INGEST-R926.11`). nextcloud-agent declares the edge and reuses the SDK key function; it defines no normalizer of its own.

## Test vectors

`tests/test_link_emission.py::test_an_event_mints_the_shared_process_key_through_the_contract`, `tests/test_link_emission.py::test_a_non_process_category_is_refused_for_that_edge_not_the_run`.
