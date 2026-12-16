# CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT — Implementation tasks

Governing spec: [spec.md](spec.md). Design: [plan.md](plan.md). Rows: [requirements.md](requirements.md).

Each task line reads `- [ ] T001 [P] [US1] <ID>-R012.4 description`. Tasks run producer first; a checked task has landed.

- [x] T001 [US1] CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R001 Default content.
- [x] T002 [US1] CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R002 The ontology rolls up to core.
- [x] T003 [US1] CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R003 Each prompt is an agent definition.
- [x] T004 [US1] CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R004 A skill per domain plus the asset-publishing workflow.
- [x] T005 [US1] CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R005 Surface contracts.
- [x] T006 [US2] CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R006 The pack extends only the core ontology.
- [ ] T007 CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R007 Serve the surface through the package aggregator: keep the declaration module as the re-export, keep the served surface byte-identical and bind the differential test.
- [ ] T008 [US1] CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R008 Commit the narration source (docs/video/script.json + scene.json) and the scene content digest record.
- [ ] T009 [US1] CONN-NEXTCLOUD-AGENT-CONNECTOR-CONTENT-R009 Bind the contract test, embed the video by release asset URL in README.md and keep the digest record in step with the sources.
