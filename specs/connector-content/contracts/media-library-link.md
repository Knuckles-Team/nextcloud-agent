# Contract — the media-library-link key emitted by nextcloud-agent

Provider: scion-sdk SCION-SOURCE-INGEST-R926.15
Consumer: nextcloud-agent CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008

## Wire shape

A `File` record carries one `hasLinkKey` relationship to the shared key node `linkkey:media-library-link:<key>` as the `peer` of the `media-library-link` contract. The key is `media:<sha256 digest>`, read from the record field `checksums.sha256` and minted by the contract's own normalizer, so every connector that names the contract reaches the same node. The key node is an entity of type `LinkKey` with the properties `contract` and `key`. A file the server stored no SHA-256 checksum for emits no edge and no refusal.

## Refusal codes

`LINK_KEY_INVALID`: the field value is no usable key for the contract. The refusal is per edge: the record keeps its other edges, the batch is submitted and the run completes, with the refusal counted and sampled in the sync report. `LINK_CONTRACT_UNKNOWN` and `LINK_ROLE_CLASS_MISMATCH` are declaration errors of the connector and fail at load, before any sync.

## Authoritative types

The contract entry, its key function and its role and class lists are authoritative in scion-sdk (`scion_sdk.links`, `SCION-SOURCE-INGEST-R926.15`). nextcloud-agent declares the edge and reuses the SDK key function; it defines no normalizer of its own.

## Test vectors

`tests/test_link_emission.py::test_a_file_mints_the_shared_media_key_through_the_contract`, `tests/test_link_emission.py::test_an_unusable_checksum_is_refused_for_that_edge_not_the_run`.
