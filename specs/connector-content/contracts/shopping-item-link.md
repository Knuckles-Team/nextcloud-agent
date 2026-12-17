# shopping-item-link: shopping-list task

Provider: scion-sdk SCION-SOURCE-INGEST-R926.22
Consumer: nextcloud-agent CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008

## Wire shape

A shopping-list task record emits one `hasLinkKey` relationship to the shared key node `linkkey:shopping-item-link:item:<name>`. The node carries `contract` = `shopping-item-link` and `key`. The name is the food or item name in lower case with quantities, units and punctuation removed and words joined by hyphens. The role is peer, shared with recipe connectors. A name that maps to more than one key emits no key and is reported as a suggestion for a person to confirm.

## Refusal codes

- `LINK_KEY_INVALID`: the field the key is read from is no usable key. The connector refuses that one edge, counts it in the run report and still writes the record.
- `LINK_KEY_AMBIGUOUS`: the name has more than one candidate key. The connector refuses that one edge and reports the candidates.
- `LINK_ROLE_CLASS_MISMATCH`: the declared role or record type is not one the contract lists. The declaration refuses at load, before any sync.

## Authoritative types

The `shopping-item-link` contract entry and its key function in scion-sdk (`scion_sdk/links/entries.py`, `scion_sdk/links/keys.py`); `EdgeSpec` in `scion_sdk/manifest/sources.py`.

## Test vectors

`tests/links/fixtures/shopping_item.json` in scion-sdk, and the emission test of this repository.
