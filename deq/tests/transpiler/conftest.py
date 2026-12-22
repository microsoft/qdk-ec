import pytest

from deq.transpiler.actions import synthesis


@pytest.fixture
def skip_action_compilation(monkeypatch):
    """Skip the final library build of an emitted ACTION.

    The compiler does not accept ACTION blocks yet. ``synthesize_action_circuit``
    has already audited the candidate with ``validate_compiled_action`` against
    the library compiled without contracts.
    """
    monkeypatch.setattr(synthesis, "build_jit_library", lambda *_, **__: None)
