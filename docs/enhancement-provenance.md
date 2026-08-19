# Enhancement stack provenance and licensing

The task-scoped enhancement code in `src/routing/enhancement.py` is a new,
independent implementation for this repository. Its design was informed by
runtime behavior inspected in the sibling private `fullduplexharness` project:

- `.h20tmp/agent_backend.py`
- `.h20tmp/family_router.py`
- `.h20tmp/param_compiler_v4.py`
- `evolution` CMTF/runtime imports referenced by that backend

No license file was present in either inspected repository, and the sibling
runtime files do not carry license headers. They must therefore be treated as
private/all-rights-reserved material, not as permissively licensed source.
This repository does not copy their large rule tables or implementation.

The adaptation keeps only the architectural constraints needed by this
experiment: candidate-bounded correction, same-Toolset family routing,
task-evidence-only parameter inference, abstention on ambiguity, and an
auditable before/after trace. It does not use BM25, embeddings, vector search,
top-k retrieval, or private CMTF data.

Canonical taxonomy artifacts identify their source as
`car_control_tools.json` and record SHA-256
`bf7e9d9d1218c266392ca85ad07ff9708eab78af8bdaaad47d28b07c33c08214`.
That source catalog is not committed. Generated taxonomy/schema files preserve
source and integrity metadata but do not establish a redistribution license.
