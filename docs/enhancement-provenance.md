# Enhancement stack provenance and licensing

`src/routing/enhancement.py` is a new implementation for this repository. Its
architecture was informed by private sibling runtime files
`.h20tmp/agent_backend.py`, `.h20tmp/family_router.py`, and
`.h20tmp/param_compiler_v4.py`.

Neither inspected repository contains a license file and those source files
carry no license header. They are therefore treated as private/all-rights-
reserved material. No private rule table or implementation was copied.

This adaptation only keeps the experiment constraints: each splitter-produced
task is classified independently; CMTF and family routing see only that
task-local query and the classified static Toolset; typed parameter inference
also sees only that task query. Corrections cannot leave the Toolset, ambiguous
matches abstain, and every stage records before/after/reason. There is no BM25,
embedding, vector, or top-k retrieval.

Generated taxonomy data records source `car_control_tools.json` with SHA-256
`bf7e9d9d1218c266392ca85ad07ff9708eab78af8bdaaad47d28b07c33c08214`.
The source catalog is not committed, and this provenance does not itself grant
a redistribution license.
