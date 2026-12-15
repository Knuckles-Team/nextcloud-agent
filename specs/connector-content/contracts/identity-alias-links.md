# Contract — the identity-alias-links key emitted by nextcloud-agent

Provider: scion-sdk SCION-SOURCE-INGEST-R926.13
Consumer: nextcloud-agent CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010

## Wire shape

A `ContactCard` record carries one `hasLinkKey` relationship per email to the shared key node `linkkey:identity-alias-links:<key>` as the `peer` of the `identity-alias-links` contract. The key is `person:<keyed digest of the lower-case email>`, read from the record field `emails.address` and minted by the contract's own normalizer under the tenant pseudonymization key, so every connector that names the contract reaches the same node. The key node is an entity of type `LinkKey` with the properties `contract` and `key`. The read keeps the emails a list of mappings, so no raw address is stored as a record property.

## Refusal codes

`LINK_KEY_INVALID`: the address value is no usable key for the contract — including with no tenant pseudonymization key configured. The refusal is per edge: the record keeps its other edges, the batch is submitted and the run completes, with the refusal counted and sampled in the sync report. `LINK_CONTRACT_UNKNOWN` and `LINK_ROLE_CLASS_MISMATCH` are declaration errors of the connector and fail at load, before any sync.

## Authoritative types

The contract entry, its key function and its role and class lists are authoritative in scion-sdk (`scion_sdk.links`, `SCION-SOURCE-INGEST-R926.13`). nextcloud-agent declares the edge and reuses the SDK key function; it defines no normalizer of its own.

## Test vectors

`tests/test_link_emission.py::test_a_contact_mints_the_shared_person_key_through_the_contract`, `tests/test_link_emission.py::test_an_unusable_address_is_refused_for_that_edge_not_the_run`.
