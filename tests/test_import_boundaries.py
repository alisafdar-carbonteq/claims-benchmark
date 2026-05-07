from __future__ import annotations

import ast
from pathlib import Path


PACKAGE_DIRS = {
    "claimbench_core": Path("packages/claimbench-core/src/claimbench_core"),
    "claimbench_data": Path("packages/claimbench-data/src/claimbench_data"),
    "claimbench_benchmark": Path("packages/claimbench-benchmark/src/claimbench_benchmark"),
    "claimbench_sft": Path("packages/claimbench-sft/src/claimbench_sft"),
    "claimbench_report": Path("packages/claimbench-report/src/claimbench_report"),
    "claimbench_review": Path("packages/claimbench-review/src/claimbench_review"),
}
PRESENTATION_DIRS = {
    "claimbench_data": Path("packages/claimbench-data/src/presentation/claimbench_data"),
    "claimbench_benchmark": Path("packages/claimbench-benchmark/src/presentation/claimbench_benchmark"),
    "claimbench_sft": Path("packages/claimbench-sft/src/presentation/claimbench_sft"),
    "claimbench_report": Path("packages/claimbench-report/src/presentation/claimbench_report"),
    "claimbench_review": Path("packages/claimbench-review/src/presentation/claimbench_review"),
}
WORKSPACE_IMPORTS = set(PACKAGE_DIRS)
OLD_ROOT_DIRS = {
    "adapters",
    "cli",
    "config",
    "contracts",
    "infrastructure",
    "platforms",
    "presentation",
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
    for package_name in PACKAGE_DIRS:
        if package_name != "claimbench_core":
            _assert_only_self_and_core_workspace_imports(package_name)


def test_core_imports_no_workspace_packages() -> None:
    workspace_imports = _imports_under(PACKAGE_DIRS["claimbench_core"]) & WORKSPACE_IMPORTS

    assert workspace_imports <= {"claimbench_core"}


def test_carbonteq_layered_root_directories_are_used() -> None:
    for root in PACKAGE_DIRS.values():
        stale = sorted(path.name for path in root.iterdir() if path.is_dir() and path.name in OLD_ROOT_DIRS)
        stale_files = sorted(path.name for path in root.iterdir() if path.is_file() and path.name in OLD_ROOT_FILES)

        assert stale == []
        assert stale_files == []


def test_presentation_lives_beside_package_import_root() -> None:
    for package_name, presentation_root in PRESENTATION_DIRS.items():
        assert presentation_root.is_dir()
        assert not (PACKAGE_DIRS[package_name] / "presentation").exists()


def test_application_workflow_and_ports_follow_file_naming_conventions() -> None:
    for root in PACKAGE_DIRS.values():
        workflows = root / "application" / "workflow"
        if workflows.exists():
            assert all(
                path.name == "__init__.py" or path.name.endswith("_workflow.py")
                for path in workflows.glob("*.py")
            )
        assert not (root / "application" / "workflows").exists()

        ports = root / "application" / "ports"
        if ports.exists():
            assert all(
                path.name == "__init__.py" or path.name.endswith("_port.py")
                for path in ports.glob("*.py")
            )


def test_application_dto_modules_do_not_contain_top_level_mapper_functions() -> None:
    for root in PACKAGE_DIRS.values():
        dto_root = root / "application" / "dto"
        if not dto_root.exists():
            continue
        for path in dto_root.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            top_level_functions = [
                node.name
                for node in tree.body
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            assert top_level_functions == [], path


def test_review_orchestration_does_not_keep_old_service_modules() -> None:
    services = PACKAGE_DIRS["claimbench_review"] / "application" / "services"
    if not services.exists():
        return

    service_files = sorted(path.name for path in services.glob("*.py") if path.name != "__init__.py")

    assert service_files == []
    assert not (services / "review_query_service.py").exists()


def test_infra_adapters_live_only_in_services_directory() -> None:
    for root in PACKAGE_DIRS.values():
        infra = root / "infra"
        if not infra.exists():
            continue

        child_dirs = sorted(
            path.name
            for path in infra.iterdir()
            if path.is_dir() and path.name != "__pycache__"
        )
        assert child_dirs in (["services"], ["config", "services"])
        nested_dirs = [
            path
            for path in (infra / "services").rglob("*")
            if path.is_dir() and path.name != "__pycache__"
        ]
        assert nested_dirs == []
        assert not (root / "infrastructure").exists()


def test_domain_does_not_import_same_package_infrastructure() -> None:
    for package_name, root in PACKAGE_DIRS.items():
        domain_root = root / "domain"
        if not domain_root.exists():
            continue
        imports = _imports_under(domain_root)
        assert f"{package_name}.infra" not in imports
        assert f"{package_name}.application" not in imports
        assert "presentation" not in imports


def test_application_layer_does_not_import_infrastructure() -> None:
    for package_name, root in PACKAGE_DIRS.items():
        application_root = root / "application"
        if not application_root.exists():
            continue
        imports = _imports_under(application_root)
        infrastructure_imports = sorted(
            value
            for value in imports
            if value.endswith(".infra") or ".infra." in value or value == "presentation"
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
    roots = [*PACKAGE_DIRS.values(), *(root.parent for root in PRESENTATION_DIRS.values())]
    for root in roots:
        for path in root.rglob("*.py"):
            imports = _imports_in_file(path)
            if not imports & banned_roots:
                continue
            relative = path.relative_to(root)
            allowed = (
                len(relative.parts) >= 3
                and relative.parts[0] == "infra"
                and relative.parts[1] == "services"
            ) or root.name == "presentation"
            assert allowed, path


def test_benchmark_package_has_no_cost_or_plot_generation() -> None:
    benchmark_root = PACKAGE_DIRS["claimbench_benchmark"]
    for path in benchmark_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8").lower()
        assert "cost" not in source, path
        assert "matplotlib" not in source, path
        assert "plot" not in source, path


def test_infra_adapter_modules_use_adapter_suffix() -> None:
    ignored = {"__init__.py"}
    allowed_non_adapters = {
        "benchmark_application_factory.py",
        "benchmark_provider_factory.py",
        "data_application_factory.py",
        "data_explorer_service.py",
        "review_application_factory.py",
        "sft_adapter_registry_factory.py",
    }
    for root in PACKAGE_DIRS.values():
        services = root / "infra" / "services"
        if not services.exists():
            continue
        for path in services.glob("*.py"):
            if path.name in ignored or path.name in allowed_non_adapters:
                continue
            assert path.name.endswith("_adapter.py"), path


def test_obsolete_infra_orchestration_modules_are_removed() -> None:
    obsolete = {
        "generic_sft_dataset_builder.py",
        "recompute_quality_service.py",
        "run_benchmark_service.py",
    }
    for root in PACKAGE_DIRS.values():
        services = root / "infra" / "services"
        if not services.exists():
            continue
        existing = {path.name for path in services.glob("*.py")}
        assert not (existing & obsolete), services


def test_workflow_constructors_do_not_accept_callable_handler_delegates() -> None:
    for root in PACKAGE_DIRS.values():
        workflows = root / "application" / "workflow"
        if not workflows.exists():
            continue
        for path in workflows.glob("*.py"):
            source = path.read_text(encoding="utf-8")
            assert "Callable" not in source, path
            assert "handler" not in source.lower(), path


def test_benchmark_workflow_uses_parser_and_scorer_ports() -> None:
    source = (
        PACKAGE_DIRS["claimbench_benchmark"]
        / "application"
        / "workflow"
        / "benchmark_application_workflow.py"
    ).read_text(encoding="utf-8")

    assert "self.response_parser.parse(" in source
    assert "self.scorer.score(" in source
    assert "parse_model_response(" not in source
    assert "score_prediction(" not in source


def test_report_workflow_uses_report_ports() -> None:
    source = (
        PACKAGE_DIRS["claimbench_report"]
        / "application"
        / "workflow"
        / "generate_report_workflow.py"
    ).read_text(encoding="utf-8")

    assert "self.run_catalog.list_runs(" in source
    assert "self.run_selector.select(" in source
    assert "self.data_loader.load(" in source
    assert "self.chart_renderer.render(" in source
    assert "self.bundle_writer.write(" in source


def test_data_workflows_use_declared_ports() -> None:
    source = (
        PACKAGE_DIRS["claimbench_data"]
        / "application"
        / "workflow"
        / "data_preparation_workflow.py"
    ).read_text(encoding="utf-8")

    assert "self.reader.iter_rows(" in source
    assert "self.extractor.iter_claim_rows(" in source
    assert "self.split_strategy.split(" in source
    assert "self.writer.write_jsonl(" in source
    assert "self.publisher.publish(" in source


def test_env_example_matches_refactored_runtime_contract() -> None:
    env_example = Path(".env.example").read_text(encoding="utf-8")

    expected = {
        "CLAIMBENCH_SFT_SPEC_URI",
        "HF_TOKEN",
        "WANDB_API_KEY",
        "CLAIMBENCH_REVIEW_REPO_ROOT",
        "CLAIMBENCH_RUNPOD_BASE_URL",
        "GOOGLE_GENERATIVE_AI_API_KEY",
    }
    removed = {
        "CLAIMBENCH_GOOGLE_INPUT_TOKEN_RATE_PER_1M",
        "CLAIMBENCH_GOOGLE_OUTPUT_TOKEN_RATE_PER_1M",
        "CLAIMBENCH_POD_RATE_PER_SECOND",
        "CLAIMBENCH_STORAGE_PRORATION_USD",
        "CLAIMBENCH_POD_GPU_SKU",
        "CLAIMBENCH_POD_REGION",
        "CLAIMBENCH_POD_ID",
    }
    assert all(f"{name}=" in env_example for name in expected)
    assert not any(name in env_example for name in removed)


def test_review_package_does_not_depend_on_benchmark_package() -> None:
    pyproject = Path("packages/claimbench-review/pyproject.toml").read_text(encoding="utf-8")

    assert "claimbench-benchmark" not in pyproject


def _workspace_imports() -> set[str]:
    imports: set[str] = set()
    for root in PACKAGE_DIRS.values():
        imports |= _imports_under(root)
    return imports


def _assert_only_self_and_core_workspace_imports(package_name: str) -> None:
    workspace_imports = _imports_under(PACKAGE_DIRS[package_name]) & WORKSPACE_IMPORTS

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
