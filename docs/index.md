# Nextcloud

Connects to Nextcloud so you can list files, create calendar events, add contacts, share folders, and manage users and groups.

**Ask your agent**

- Which files are in the shared project folder?
- What events are on my calendar this week?
- Who can access the shared budget folder?

**Use it through Arbora.** Connect your assistant once with `arbora plugin install --harness <your harness>`,
then ask in plain words, or look for its tools with `find(intent="Nextcloud tools")`. [How to use Arbora](/use/).

**Install it on its own**

```
pip install nextcloud-agent
```

**What needs your approval.** Anything that changes data asks first, for example `nextcloud_add_participant`, `nextcloud_add_user_to_group`, `nextcloud_assign_card_user`, `nextcloud_copy_item`.

## Overview

`nextcloud-agent` wraps the Nextcloud WebDAV, CalDAV, CardDAV, and OCS REST surfaces
with typed, deterministic MCP tools, and ships a graph agent that an operator or
upstream orchestrator can call. It provides:

- **`NextcloudAPI`** — a `requests`-based client over the Nextcloud WebDAV /
  CalDAV / CardDAV / OCS / app REST endpoints, composed from per-domain sub-clients
  (files, shares, calendar and tasks, contacts, Talk, Deck, notes, office, activity,
  administration).
- **One typed MCP tool per operation** — 89 `nextcloud_<operation>` tools, grouped
  into ten domains, each domain gated by a toggle environment variable.
- **Skills, prompts and ontology** — a skill per domain plus the asset-publishing
  workflow, agent-defining prompts per business role, and an ontology of the tools,
  tool-use contracts and data locations.
- **An integrated A2A agent** — a Pydantic-AI graph agent (console script
  `nextcloud-agent`) with an optional web UI that calls the MCP server.

## Explore the documentation

<div class="grid cards" markdown>

- :material-rocket-start: **[Installation](installation.md)** — pip, source, uv, and the prebuilt Docker image.
- :material-server-network: **[Deployment](deployment.md)** — run the MCP server and the agent, Docker Compose, Caddy + Technitium.
- :material-console: **[Usage](usage.md)** — the MCP tools, the `NextcloudAPI` client, and the agent CLI.
- :material-database-cog: **[Backing Platform](platform.md)** — deploy Nextcloud with Docker.
- :material-sitemap: **[Overview](overview.md)** — the per-operation tool surface and ecosystem role.
- :material-tag-multiple: **[Concepts](concepts.md)** — the `CONCEPT:NC-*` registry.

</div>

## Quick start

```bash
pip install nextcloud-agent
nextcloud-mcp                    # stdio MCP server (default transport)
```

Connect it to a Nextcloud instance:

```bash
export NEXTCLOUD_URL=https://nextcloud.example.com
export NEXTCLOUD_USERNAME=your-user
export NEXTCLOUD_PASSWORD=your-app-password
nextcloud-mcp --transport streamable-http --host 0.0.0.0 --port 8000
```

See **[Installation](installation.md)** and **[Deployment](deployment.md)** for the
full matrix (PyPI, Docker image, all transports, the agent server, reverse proxy,
DNS).
