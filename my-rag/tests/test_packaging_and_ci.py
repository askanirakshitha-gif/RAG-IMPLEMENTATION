from pathlib import Path

MY_RAG_DIR = Path(__file__).resolve().parent.parent


def test_docker_compose_and_dockerfiles_exist():
    compose = MY_RAG_DIR / "docker-compose.yml"
    backend_df = MY_RAG_DIR / "Dockerfile"
    frontend_df = MY_RAG_DIR / "frontend" / "Dockerfile"

    assert compose.exists()
    assert backend_df.exists()
    assert frontend_df.exists()

    text = compose.read_text(encoding="utf-8")
    for svc in ("redis:", "backend:", "worker:", "frontend:"):
        assert svc in text


def test_github_actions_workflow_exists():
    wf = MY_RAG_DIR / ".github" / "workflows" / "tests.yml"
    assert wf.exists()
    content = wf.read_text(encoding="utf-8")
    assert "pytest" in content
    assert "npm run lint" in content
    assert "npm run build" in content


def test_readme_contains_architecture_eval_limitations_and_demo():
    readme = MY_RAG_DIR / "README.md"
    assert readme.exists()
    content = readme.read_text(encoding="utf-8")
    assert "```mermaid" in content
    assert "## Evaluation Results" in content
    assert "## Limitations" in content
    assert "2-Minute Demo Script" in content
    assert "75%" in content and "80%" in content and "STALE" in content
