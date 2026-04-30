from __future__ import annotations

import ast
from pathlib import Path


PACKAGE_ROOTS = {
    "claimbench_core": Path("packages/claimbench-core/src/claimbench_core"),
    "claimbench_data": Path("packages/claimbench-data/src/claimbench_data"),
    "claimbench_benchmark": Path("packages/claimbench-benchmark/src/claimbench_benchmark"),
    "claimbench_sft": Path("packages/claimbench-sft/src/claimbench_sft"),
    "claimbench_report": Path("packages/claimbench-report/src/claimbench_report"),
    "claimbench_review": Path("packages/claimbench-review/src/claimbench_review"),
}
OLD_ROOT_DIRS = {
    "adapters",
    "cli",
    "config",
    "contracts",
    "platforms",
    "prompts",
    "report_templates",
    "schemas",
    "use_cases",
}
OLD_ROOT_FILES = {
    "adapters.py",
    "application.py",
    "contracts.py",
    "providers.py",
}


def test_no_old_claimbench_namespace_imports_remain() -> None:
    imports = _workspace_imports()

    assert "claimbench" not in imports


def test_sft_imports_only_core_among_workspace_packages() -> None:
    _assert_only_self_and_core_workspace_imports("claimbench_sft")


def test_benchmark_does_not_import_data_sft_report_or_review() -> None:
    _assert_only_self_and_core_workspace_imports("claimbench_benchmark")


def test_review_does_not_import_data_builders_or_sft() -> None:
    _assert_only_self_and_core_workspace_imports("claimbench_review")


def test_functional_packages_import_only_self_and_core_workspace_packages() -> None:
    for package_name in PACKAGE_ROOTS:
        if package_name != "claimbench_core":
            _assert_only_self_and_core_workspace_imports(package_name)


def test_core_imports_no_workspace_packages() -> None:
    workspace_imports = _imports_under(PACKAGE_ROOTS["claimbench_core"]) & set(PACKAGE_ROOTS)

    assert workspace_imports <= {"claimbench_core"}


def test_carbonteq_layered_root_directories_are_used() -> None:
    for root in PACKAGE_ROOTS.values():
        stale = sorted(path.name for path in root.iterdir() if path.is_dir() and path.name in OLD_ROOT_DIRS)
        stale_files = sorted(path.name for path in root.iterdir() if path.is_file() and path.name in OLD_ROOT_FILES)

        assert stale == []
        assert stale_files == []


def test_application_workflows_and_ports_follow_file_naming_conventions() -> None:
    for root in PACKAGE_ROOTS.values():
        workflows = root / "application" / "workflows"
        if workflows.exists():
            assert all(
                path.name == "__init__.py" or path.name.endswith("_workflow.py")
                for path in workflows.glob("*.py")
            )

        ports = root / "application" / "ports"
        if ports.exists():
            assert all(
                path.name == "__init__.py" or path.name.endswith("_port.py")
                for path in ports.glob("*.py")
            )


def test_infrastructure_adapters_live_only_in_services_directory() -> None:
    for root in PACKAGE_ROOTS.values():
        infrastructure = root / "infrastructure"
        if not infrastructure.exists():
            continue

        child_dirs = sorted(
            path.name
            for path in infrastructure.iterdir()
            if path.is_dir() and path.name != "__pycache__"
        )
        assert child_dirs == ["services"]
        nested_dirs = [
            path
            for path in (infrastructure / "services").rglob("*")
            if path.is_dir() and path.name != "__pycache__"
        ]
        assert nested_dirs == []


def test_domain_does_not_import_same_package_infrastructure() -> None:
    for package_name, root in PACKAGE_ROOTS.items():
        domain_root = root / "domain"
        if not domain_root.exists():
            continue
        imports = _imports_under(domain_root)
        assert f"{package_name}.infrastructure" not in imports


def test_application_layer_does_not_import_infrastructure() -> None:
    for package_name, root in PACKAGE_ROOTS.items():
        application_root = root / "application"
        if not application_root.exists():
            continue
        imports = _imports_under(application_root)
        infrastructure_imports = sorted(
            value
            for value in imports
            if value.endswith(".infrastructure") or ".infrastructure." in value
        )
        assert infrastructure_imports == [], package_name


def test_provider_sdk_imports_stay_in_infrastructure_or_presentation() -> None:
    banned_roots = {
        "datasets",
        "fastapi",
        "google",
        "httpx",
        "huggingface_hub",
        "matplotlib",
        "pymupdf",
        "trl",
        "unsloth",
        "uvicorn",
        "wandb",
    }
    for root in PACKAGE_ROOTS.values():
        for path in root.rglob("*.py"):
            imports = _imports_in_file(path)
            if not imports & banned_roots:
                continue
            relative = path.relative_to(root)
            allowed = (
                len(relative.parts) >= 3
                and relative.parts[0] == "infrastructure"
                and relative.parts[1] == "services"
            ) or relative.parts[0] == "presentation"
            assert allowed, path


def test_benchmark_package_has_no_cost_or_plot_generation() -> None:
    benchmark_root = PACKAGE_ROOTS["claimbench_benchmark"]
    for path in benchmark_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8").lower()
        assert "cost" not in source, path
        assert "matplotlib" not in source, path
        assert "plot" not in source, path


def test_review_package_does_not_depend_on_benchmark_package() -> None:
    pyproject = Path("packages/claimbench-review/pyproject.toml").read_text(encoding="utf-8")

    assert "claimbench-benchmark" not in pyproject


def _workspace_imports() -> set[str]:
    imports: set[str] = set()
    for root in PACKAGE_ROOTS.values():
        imports |= _imports_under(root)
    return imports


def _assert_only_self_and_core_workspace_imports(package_name: str) -> None:
    workspace_imports = _imports_under(PACKAGE_ROOTS[package_name]) & set(PACKAGE_ROOTS)

    assert workspace_imports <= {package_name, "claimbench_core"}


def _imports_under(root: Path) -> set[str]:
    imports: set[str] = set()
    for path in root.rglob("*.py"):
        imports |= _imports_in_file(path)
    return imports


def _imports_in_file(path: Path) -> set[str]:
    imports: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".", 2)[0])
                imports.add(".".join(alias.name.split(".", 2)[:2]))
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".", 2)[0])
            imports.add(".".join(node.module.split(".", 2)[:2]))
    return imports
