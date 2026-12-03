"""Program export needs shape metadata, not ACTION or decoder analysis."""

from unittest.mock import Mock

import pytest

from deq.circuit.parser import parse
from deq.transpiler import jit_library_builder as builder
from deq.transpiler.program_artifacts import transpile_program

SOURCE = """
CODE Q [[1,1]] { LOGICAL X0 Z0 }
@PRIVATE
GADGET Prep { R 0 X_ERROR(0.01) 0 OUTPUT Q 0 }
ACTION { R 0 OUTPUT Q 0 }
GADGET Read { INPUT Q 0 M(0.01) 0 READOUT AUTO }
ACTION { INPUT Q 0 M 0 }
COMPOSE Inner { Prep 0 Read 0 }
ACTION { MPAD 0 }
COMPOSE Outer { REPEAT 2 { Inner } }
ACTION { MPAD 0 0 }
PROGRAM Run { Outer }
"""


def test_program_only_never_calls_decoder_construction(monkeypatch):
    document = parse(SOURCE)
    for name in (
        "build_jit_library",
        "_build_jit_gadget_type",
        "transpile_compose_jit_gadget_type",
        "synthesize_action",
    ):
        monkeypatch.setattr(builder, name, Mock(side_effect=AssertionError(name)))
    library = builder.build_jit_program(document)
    assert [g.base.name for g in library.gadget_types] == ["Read", "Inner", "Outer"]
    assert set(library.metadata.fields) == {"private_gadgets"}
    for gadget in library.gadget_types:
        assert not gadget.finished_checks
        assert not gadget.unfinished_checks
        assert not gadget.errors
        assert not gadget.base.correction_propagation.i
        assert not gadget.base.HasField("loss_model")
        assert not gadget.base.HasField("physical_correction")
        assert not gadget.base.HasField("readout_propagation")
        assert all(not readout.measurement_indices for readout in gadget.base.readouts)
    outer = library.gadget_types[-1]
    assert len(outer.base.measurements) == len(outer.base.readouts) == 2


@pytest.mark.parametrize(
    "source",
    [
        """
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET G { R 0 H 0 OUTPUT Q 0 } ACTION { R 0 OUTPUT Q 0 }
        GADGET Read { INPUT Q 0 M 0 READOUT M0 }
        PROGRAM Run { G 0 Read 0 }
    """,
        """
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET Prep { R 0 OUTPUT Q 0 }
        COMPOSE G { Prep 0 OUTPUT Q 0 } ACTION { RX 0 OUTPUT Q 0 }
        GADGET Read { INPUT Q 0 M 0 READOUT M0 }
        PROGRAM Run { G 0 Read 0 }
    """,
        """
        GADGET G { RX 0 M 0 READOUT AUTO } ACTION { MPAD 0 0 }
        PROGRAM Run { G }
    """,
        """
        GADGET G { RX 0 T 0 M 0 READOUT M0 } ACTION { RX 0 T 0 M 0 }
        PROGRAM Run { G }
    """,
    ],
)
def test_action_validation_belongs_to_decoder_build(source):
    document = parse(source)
    exported = transpile_program(document, "Run", decoder_data=False)
    assert exported.circuit
    with pytest.raises(ValueError, match="ACTION"):
        builder.build_jit_library(document)


@pytest.mark.parametrize("action", ["", "ACTION { MPAD 0 }"])
def test_program_only_export_keeps_authored_loss(action):
    source = f"""
        GADGET G {{ R 0 LOSS_ERROR(0.1) 0 X_ERROR(0.01) 0 M 0 READOUT AUTO }}
        ACTION {{ MPAD 0 }}
        COMPOSE C {{ G }} {action}
        PROGRAM Run {{ C }}
    """
    artifacts = transpile_program(parse(source), "Run", decoder_data=False)
    assert "LOSS_ERROR(0.1)" in artifacts.circuit
    assert "X_ERROR(0.01)" in artifacts.circuit
    assert artifacts.partition == [1]
    assert not artifacts.library.metadata.fields
    assert not any(
        g.base.HasField("loss_model") for g in artifacts.library.gadget_types
    )


def test_raw_export_supports_noise_outside_the_decoder_analysis_scope():
    source = """
        GADGET G { HERALDED_ERASE(0.1) 0 M 0 READOUT M1 }
        ACTION { M 0 }
        PROGRAM Run { G }
    """
    artifacts = transpile_program(parse(source), "Run", decoder_data=False)
    assert "HERALDED_ERASE(0.1)" in artifacts.circuit
    assert artifacts.partition == [2]


def test_program_only_export_executes_physical_loss_with_qdk():
    import qdk.stim
    from qdk._native import Result
    from qdk.simulation import run_qir

    source = """
        GADGET G { R 0 LOSS_ERROR(1) 0 M 0 READOUT AUTO }
        ACTION { MPAD 0 }
        COMPOSE C { G } ACTION { MPAD 0 }
        PROGRAM Run { C }
    """
    artifacts = transpile_program(parse(source), "Run", decoder_data=False)
    qir, noise = qdk.stim.compile(artifacts.circuit, None)
    shots = run_qir(qir, shots=4, noise=noise, seed=7, type="clifford")
    assert shots == [[Result.Loss]] * 4


def test_sampler_defers_action_validation_until_library_access():
    from deq.runtime import Sampler

    source = """
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET G { R 0 H 0 OUTPUT Q 0 } ACTION { R 0 OUTPUT Q 0 }
        GADGET Read { INPUT Q 0 M 0 READOUT M0 }
        COMPOSE Factory { G 0 Read 0 } ACTION { MPAD 0 }
        PROGRAM Run { Factory }
    """
    sampler = Sampler.from_source(source, program="Run", seed=0)
    assert len(sampler.sample(2)) == 2
    with pytest.raises(ValueError, match="ACTION"):
        _ = sampler.library
