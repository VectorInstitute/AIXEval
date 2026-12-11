"""Optional extras: importing aixeval never needs a provider SDK or torch."""

import subprocess
import sys

import pytest

from aixeval._optional import raise_missing_extra
from aixeval.judge.config import build_client


def _missing(name: str) -> ModuleNotFoundError:
    return ModuleNotFoundError(f"No module named {name!r}", name=name)


def test_rewrites_a_missing_extra_package_into_an_install_hint() -> None:
    with pytest.raises(ModuleNotFoundError, match=r"aixeval\[gemini\]") as info:
        raise_missing_extra(_missing("google"), package="google.genai", extra="gemini")
    assert "'google.genai' is not installed" in str(info.value)


def test_matches_any_of_several_packages() -> None:
    with pytest.raises(ModuleNotFoundError, match=r"'PIL' is not installed.*aixeval\[metrics\]"):
        raise_missing_extra(_missing("PIL"), package=("torch", "PIL"), extra="metrics")


def test_leaves_an_unrelated_missing_module_alone() -> None:
    original = _missing("some_transitive_dep")
    with pytest.raises(ModuleNotFoundError) as info:
        raise_missing_extra(original, package="anthropic", extra="anthropic")
    assert info.value is original


def test_a_missing_provider_sdk_fails_at_build_time_with_its_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    # sys.modules[name] = None makes `import name` raise ModuleNotFoundError,
    # exactly as if the SDK were not installed.
    monkeypatch.setitem(sys.modules, "anthropic", None)
    monkeypatch.delitem(sys.modules, "aixeval.judge.client", raising=False)
    with pytest.raises(ModuleNotFoundError, match=r"pip install 'aixeval\[anthropic\]'"):
        build_client("anthropic")


def test_core_imports_load_no_provider_sdk_or_heavy_dependency() -> None:
    # A fresh interpreter: this process has already imported the SDKs.
    code = (
        "import sys, aixeval, aixeval.ingest, aixeval.scorecard, aixeval.judge\n"
        "heavy = ('anthropic', 'openai', 'google.genai', 'torch', 'bert_score', 'transformers', 'streamlit')\n"
        "print(','.join(m for m in heavy if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == ""


def test_star_import_of_judge_needs_no_provider_sdk() -> None:
    # Tools that walk __all__ (IDEs, doc generators, `import *`) must not
    # trigger a provider import, so the lazy client classes stay out of it.
    code = (
        "import sys\n"
        "for name in ('anthropic', 'openai', 'google', 'google.genai'):\n"
        "    sys.modules[name] = None\n"
        "from aixeval.judge import *\n"
        "import aixeval.judge as j\n"
        "assert 'ClaudeClient' not in j.__all__\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.stdout.strip() == "ok", result.stderr


def test_judge_client_classes_stay_importable_by_name() -> None:
    from aixeval.judge import OpenAICompatibleClient, VLLMClient  # noqa: PLC0415

    assert issubclass(OpenAICompatibleClient, VLLMClient)


def test_missing_gemini_sdk_gets_a_hint_even_when_the_google_namespace_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # protobuf (pulled in by streamlit, among others) installs `google`;
    # only `google.genai` is missing in that environment.
    monkeypatch.setitem(sys.modules, "google.genai", None)
    monkeypatch.delitem(sys.modules, "aixeval.judge.gemini_client", raising=False)
    with pytest.raises(ModuleNotFoundError, match=r"pip install 'aixeval\[gemini\]'"):
        build_client("gemini")
