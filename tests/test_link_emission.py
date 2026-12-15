"""File checksums, calendar events and contact emails join the fleet link contracts
(CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008, R009, R010)."""

from __future__ import annotations

import pytest
from scion_sdk import privacy_reference
from scion_sdk.ingest import load_declaration
from scion_sdk.links import get_contract, normalize_key

from tests.link_support import sync_source

PACKAGE = "nextcloud_agent"
MEDIA = "media-library-link"
PROCESS = "process-instance-link"
PERSON = "identity-alias-links"
CALENDARS = [{"href": "/cal/work/", "url": "https://cloud.example/dav/cal/work/"}]
BOOKS = [
    {"href": "/books/contacts/", "url": "https://cloud.example/dav/books/contacts/"}
]

DIGEST = "a948904f2f0f479b8f8197694b30184b0d2ed1c1cd2a1ec0fb85d299a192a447"


def _link_keys(changes) -> dict[str, dict]:
    return {e.id: e.properties for e in changes.entities if e.node_type == "LinkKey"}


def _links(changes) -> set[tuple[str, str]]:
    return {
        (r.source.id, r.target)
        for r in changes.relationships
        if r.relationship == "hasLinkKey"
    }


def _relationship_names(changes) -> set[tuple[str, str, str]]:
    return {
        (r.source.id, r.target, r.relationship) for r in changes.relationships
    }


@pytest.fixture
def tenant_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(
        "LINK_EMISSION_TEST_KEY", "nextcloud-test-tenant-key-0123456789abcdef"
    )
    monkeypatch.setenv(
        "PERSISTENCE_IDENTITY_HMAC_KEY_REF", "env://LINK_EMISSION_TEST_KEY"
    )
    privacy_reference._reference_key.cache_clear()
    yield
    privacy_reference._reference_key.cache_clear()


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008")
def test_the_checksum_source_declares_the_media_peer_edge() -> None:
    spec = load_declaration(PACKAGE).source("nextcloud-file-checksums")
    assert spec is not None and spec.record_type == "File"
    (edge,) = spec.edges
    assert (edge.contract, edge.role) == (MEDIA, "peer")
    assert (edge.relationship, edge.target_field) == ("hasLinkKey", "checksums.sha256")


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008")
async def test_a_file_mints_the_shared_media_key_through_the_contract() -> None:
    contract = get_contract(MEDIA)
    files = [
        {
            "href": "/files/svc/a.txt",
            "path": "a.txt",
            "name": "a.txt",
            "file_id": "9",
            "checksums": {"md5": "6f5902ac237024bdd0c176cb93063dc4", "sha256": DIGEST},
        },
        {
            "href": "/files/svc/b.log",
            "path": "b.log",
            "name": "b.log",
            "file_id": "10",
            "checksums": {"md5": "6f5902ac237024bdd0c176cb93063dc4"},
        },
        {
            "href": "/files/svc/c.bin",
            "path": "c.bin",
            "name": "c.bin",
            "file_id": "11",
            "checksums": {},
        },
    ]
    report, batches = await sync_source(PACKAGE, "nextcloud-file-checksums", files)
    assert report.state == "completed" and report.link_refusals == 0
    (changes,) = batches
    key = normalize_key(contract, DIGEST)
    assert key == f"media:{DIGEST}"
    assert _link_keys(changes) == {
        f"linkkey:{MEDIA}:{key}": {"contract": MEDIA, "key": key}
    }
    # Only the file with a stored SHA-256 joins; the others emit no edge and no refusal.
    assert _links(changes) == {("9", f"linkkey:{MEDIA}:{key}")}


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008")
async def test_an_unusable_checksum_is_refused_for_that_edge_not_the_run() -> None:
    files = [
        {
            "href": "/files/svc/a.txt",
            "path": "a.txt",
            "name": "a.txt",
            "file_id": "9",
            "checksums": {"sha256": "not-a-digest"},
        },
        {
            "href": "/files/svc/b.log",
            "path": "b.log",
            "name": "b.log",
            "file_id": "10",
            "checksums": {"sha256": DIGEST},
        },
    ]
    report, batches = await sync_source(PACKAGE, "nextcloud-file-checksums", files)
    assert report.state == "completed" and report.submitted == 2
    assert report.link_refusals == 1
    (sample,) = report.link_refusal_samples
    assert (sample.record_id, sample.code, sample.contract) == (
        "9",
        "LINK_KEY_INVALID",
        MEDIA,
    )
    (changes,) = batches
    assert set(_link_keys(changes)) == {f"linkkey:{MEDIA}:media:{DIGEST}"}


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009")
def test_the_event_source_declares_the_process_reference_edge() -> None:
    spec = load_declaration(PACKAGE).source("nextcloud-calendar-events")
    assert spec is not None and spec.record_type == "CalendarEvent"
    assert spec.for_each is not None
    assert (spec.for_each.source, spec.for_each.argument, spec.for_each.field) == (
        "nextcloud-calendars",
        "calendar_url",
        "url",
    )
    (edge,) = spec.edges
    assert (edge.contract, edge.role) == (PROCESS, "reference")
    assert (edge.relationship, edge.target_field) == ("loadsProcess", "categories")


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009")
async def test_an_event_mints_the_shared_process_key_through_the_contract() -> None:
    contract = get_contract(PROCESS)
    events = [
        {
            "uid": "e1",
            "summary": "Deploy",
            "categories": ["process:deploy", "Process:Review"],
            "href": "/cal/work/e1.ics",
        },
        {
            "uid": "e2",
            "summary": "Sync",
            "categories": [],
            "href": "/cal/work/e2.ics",
        },
    ]
    report, batches = await sync_source(
        PACKAGE,
        "nextcloud-calendar-events",
        events,
        parents={"nextcloud-calendars": CALENDARS},
    )
    assert report.state == "completed" and report.link_refusals == 0
    (changes,) = batches
    deploy = normalize_key(contract, "process:deploy")
    review = normalize_key(contract, "Process:Review")
    assert (deploy, review) == ("process:deploy", "process:review")
    assert _link_keys(changes) == {
        f"linkkey:{PROCESS}:{deploy}": {"contract": PROCESS, "key": deploy},
        f"linkkey:{PROCESS}:{review}": {"contract": PROCESS, "key": review},
    }
    # A reference edge emits the contract's reference relationship, not hasLinkKey.
    assert _relationship_names(changes) == {
        ("/cal/work/e1.ics", f"linkkey:{PROCESS}:{deploy}", "loadsProcess"),
        ("/cal/work/e1.ics", f"linkkey:{PROCESS}:{review}", "loadsProcess"),
    }


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009")
async def test_a_non_process_category_is_refused_for_that_edge_not_the_run() -> None:
    events = [
        {
            "uid": "e1",
            "summary": "Workshop",
            "categories": ["team sync", "process:deploy"],
            "href": "/cal/work/e1.ics",
        },
    ]
    report, batches = await sync_source(
        PACKAGE,
        "nextcloud-calendar-events",
        events,
        parents={"nextcloud-calendars": CALENDARS},
    )
    assert report.state == "completed" and report.submitted == 1
    assert report.link_refusals == 1
    (sample,) = report.link_refusal_samples
    assert (sample.record_id, sample.code, sample.contract) == (
        "/cal/work/e1.ics",
        "LINK_KEY_INVALID",
        PROCESS,
    )
    (changes,) = batches
    assert {r.target for r in changes.relationships} == {
        "linkkey:process-instance-link:process:deploy"
    }


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010")
def test_the_contact_source_declares_the_person_peer_edge() -> None:
    spec = load_declaration(PACKAGE).source("nextcloud-contact-emails")
    assert spec is not None and spec.record_type == "ContactCard"
    assert spec.for_each is not None
    assert (spec.for_each.source, spec.for_each.argument, spec.for_each.field) == (
        "nextcloud-address-books",
        "address_book_url",
        "url",
    )
    (edge,) = spec.edges
    assert (edge.contract, edge.role) == (PERSON, "peer")
    assert (edge.relationship, edge.target_field) == ("hasLinkKey", "emails.address")


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010")
async def test_a_contact_mints_the_shared_person_key_through_the_contract(
    tenant_key,
) -> None:
    contract = get_contract(PERSON)
    contacts = [
        {
            "href": "/books/contacts/c1.vcf",
            "full_name": "Ada Lovelace",
            "emails": [
                {"type": "work", "address": "Ada@Example.com"},
                {"type": "home", "address": "ada@home.example"},
            ],
        },
    ]
    report, batches = await sync_source(
        PACKAGE,
        "nextcloud-contact-emails",
        contacts,
        parents={"nextcloud-address-books": BOOKS},
    )
    assert report.state == "completed" and report.link_refusals == 0
    (changes,) = batches
    work = normalize_key(contract, "ada@example.com")
    home = normalize_key(contract, "ada@home.example")
    assert normalize_key(contract, "  ADA@example.com ") == work
    assert work.startswith("person:") and "ada" not in work
    assert _link_keys(changes) == {
        f"linkkey:{PERSON}:{work}": {"contract": PERSON, "key": work},
        f"linkkey:{PERSON}:{home}": {"contract": PERSON, "key": home},
    }
    assert _links(changes) == {
        ("/books/contacts/c1.vcf", f"linkkey:{PERSON}:{work}"),
        ("/books/contacts/c1.vcf", f"linkkey:{PERSON}:{home}"),
    }


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010")
async def test_an_unusable_address_is_refused_for_that_edge_not_the_run(
    tenant_key,
) -> None:
    contacts = [
        {
            "href": "/books/contacts/c1.vcf",
            "full_name": "Broken",
            "emails": [{"type": "work", "address": "not an address"}],
        },
        {
            "href": "/books/contacts/c2.vcf",
            "full_name": "Bob",
            "emails": [{"type": "", "address": "bob@example.com"}],
        },
    ]
    report, batches = await sync_source(
        PACKAGE,
        "nextcloud-contact-emails",
        contacts,
        parents={"nextcloud-address-books": BOOKS},
    )
    assert report.state == "completed" and report.submitted == 2
    assert report.link_refusals == 1
    (sample,) = report.link_refusal_samples
    assert (sample.record_id, sample.code, sample.contract) == (
        "/books/contacts/c1.vcf",
        "LINK_KEY_INVALID",
        PERSON,
    )
    (changes,) = batches
    assert {rid for rid, _ in _links(changes)} == {"/books/contacts/c2.vcf"}


@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008")
@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009")
@pytest.mark.spec("CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R010")
async def test_the_served_resources_declaration_carries_the_edges_end_to_end() -> None:
    import json

    from fastmcp import Client
    from scion_sdk.connector import build_server
    from scion_sdk.manifest.sources import IngestSourceDeclaration

    server = build_server(
        PACKAGE, command_args=["--transport", "stdio", "--auth-type", "none"]
    )[1]
    async with Client(server) as client:
        served = await client.read_resource("connector://resources")
    declaration = IngestSourceDeclaration.model_validate(json.loads(served[0].text))
    edges = {
        s.source_id: [(e.contract, e.role) for e in s.edges]
        for s in declaration.sources
    }
    assert edges["nextcloud-file-checksums"] == [(MEDIA, "peer")]
    assert edges["nextcloud-calendar-events"] == [(PROCESS, "reference")]
    assert edges["nextcloud-contact-emails"] == [(PERSON, "peer")]
