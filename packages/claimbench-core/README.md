# claimbench-core

Shared contracts package for ClaimBench.

Owns schemas, prompt YAMLs, manifest DTOs, ports, and small utility helpers. It must not import provider SDKs, FastAPI, trainer libraries, or workflow packages.

Public modules:

- `claimbench_core.domain`
- `claimbench_core.application.ports`
- `claimbench_core.application.services`
- `claimbench_core.infrastructure.services`
- `claimbench_core.resources.prompts`
- `claimbench_core.utils`

Onboarding:

- Add shared schemas or manifests in `domain/`.
- Add shared ABC ports in `application/ports/`.
- Add reusable framework-free helpers in `application/services/`.
- Add config or resource-backed implementations in `infrastructure/services/`.
- Add prompt YAMLs in `resources/prompts/`.
