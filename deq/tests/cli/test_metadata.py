"""Source annotations reach both native output formats without changing decoding."""

from pathlib import Path

import pytest
from google.protobuf.json_format import MessageToDict

from deq.circuit.parser import parse
from deq.circuit.body_validation import validate_metadata
from deq.cli.simulate import simulate__ler
from deq.compiler.jit_compiler import static_jit_compiler
from deq.proto import deq_bin_pb2 as pb, deq_jit_pb2 as jit_pb
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.loss.model_none import NoLossModel
from deq.transpiler.program_artifacts import transpile_program


SOURCE = '''
@METADATA(tools_code={"tags": ["data", null], "enabled": true})
CODE C [[1,1]] {
    @METADATA(tools_logical=["x", "z"])
    LOGICAL X0 Z0
}
@METADATA(tools_type="prepare")
GADGET Prepare {
    R 0
    @METADATA(tools_port={"direction": "out"})
    OUTPUT C 0
}
@CHECKS("manual", verify=0)
GADGET Read {
    @METADATA(tools_port={"direction": "in"})
    INPUT C 0
    @METADATA(tools_measurement={"basis": "Z"})
    M 0
    @METADATA(tools_readout=[1, false])
    READOUT M0
    @METADATA(tools_check={"name": "check"})
    CHECK M0
    @METADATA(tools_error={"name": "error"})
    ERROR(0.001) C0 R0
}
@METADATA(tools_type={"composition": true})
COMPOSE Pair { Prepare 0 Read 0 }
@METADATA(tools_scope="definition")
PROGRAM Sub {
    @METADATA(tools_scope="inner")
    Prepare 0
    Read 0
}
@METADATA(tools_run={"description": "metadata test", "options": {"seed": 17}})
PROGRAM Main {
    @METADATA(tools_scope="loop")
    @METADATA(tools_loop=["repeated"])
    REPEAT 2 {
        @METADATA(tools_scope="call")
        Sub()
    }
    @METADATA(tools_instance=null)
    Pair()
    ASSERT_EQ rec[-1] 0
}
'''


def annotations(message):
    return MessageToDict(message.metadata)


def check_outputs(library, compiled):
    assert annotations(library) == annotations(compiled)
    assert annotations(compiled)["tools_run"] == {"description": "metadata test", "options": {"seed": 17}}
    assert compiled.port_types[0] == library.port_types[0].base
    assert annotations(compiled.port_types[0])["tools_code"]["tags"] == ["data", None]
    assert all(annotations(observable)["tools_logical"] == ["x", "z"] for observable in compiled.port_types[0].observables)
    types = {item.base.name: item for item in library.gadget_types}
    assert annotations(types["Prepare"].base) == {"tools_type": "prepare"}
    assert annotations(types["Prepare"].base.outputs[0])["tools_port"]["direction"] == "out"
    assert annotations(types["Read"].base.inputs[0])["tools_port"]["direction"] == "in"
    for name in ("Read", "Pair"):
        gadget = types[name]
        assert annotations(gadget.base.measurements[0])["tools_measurement"] == {"basis": "Z"}
        assert annotations(gadget.base.readouts[0])["tools_readout"] == [1, False]
        assert annotations(gadget.finished_checks[0].base)["tools_check"] == {"name": "check"}
        assert annotations(gadget.errors[0].base)["tools_error"] == {"name": "error"}
    assert annotations(types["Pair"].base) == {"tools_type": {"composition": True}}
    gadgets = [item.gadget for item in compiled.program if item.WhichOneof("create") == "gadget"]
    assert gadgets == [item.gadget for item in library.program]
    assert [annotations(gadget).get("tools_scope") for gadget in gadgets] == [
        "inner", "call", "inner", "call", None,
    ]
    assert all(annotations(gadget)["tools_loop"] == ["repeated"] for gadget in gadgets[:4])
    assert annotations(gadgets[-1])["tools_instance"] is None


def test_metadata_survives_nested_calls_repeats_and_composition():
    artifacts = transpile_program(parse(SOURCE), "Main")
    check_outputs(artifacts.library, static_jit_compiler(artifacts.library))


def test_override_decorator_is_supported_on_all_metadata_targets():
    from deq.transpiler.jit_annotate import annotate

    source = parse(SOURCE.replace("@METADATA(", "@METADATA_OVERRIDE("))
    for parsed in (source, parse(annotate(source, loss_model=NoLossModel()))):
        artifacts = transpile_program(parsed, "Main")
        check_outputs(artifacts.library, static_jit_compiler(artifacts.library))


def test_annotation_roundtrip_retains_custom_metadata():
    from deq.transpiler.jit_annotate import annotate

    source = parse(SOURCE)
    annotated = annotate(source, loss_model=NoLossModel())
    artifacts = transpile_program(parse(annotated), "Main")
    check_outputs(artifacts.library, static_jit_compiler(artifacts.library))


def test_metadata_reaches_cli_output_files(tmp_path: Path):
    source = tmp_path / "source.deq"
    source.write_text(SOURCE)
    simulate__ler(
        str(source), program="Main", save=str(tmp_path / "output"),
        shots=1, errors=2, jobs=1, batch_size=1, simulator="static",
        loss_model="none", seed=17,
    )
    library = jit_pb.JitLibrary.FromString((tmp_path / "output/Main.deq.jit").read_bytes())
    compiled = pb.Library.FromString((tmp_path / "output/Main.deq.bin").read_bytes())
    check_outputs(library, compiled)


def test_stabilizer_annotations_survive_in_jit_and_static_observables():
    source = parse('''
CODE C [[3,1]] {
    LOGICAL X0*X1*X2 Z0
    @METADATA(tools_stabilizer={"group": "Z"})
    STABILIZER Z0*Z1 Z1*Z2
}
''')
    library = build_jit_library(source, jobs=1, loss_model=NoLossModel())
    compiled = static_jit_compiler(library)
    assert all(annotations(item) == {"tools_stabilizer": {"group": "Z"}} for item in library.port_types[0].stabilizers)
    assert all(annotations(item) == {"tools_stabilizer": {"group": "Z"}} for item in compiled.port_types[0].observables[2:])

def test_loss_annotations_reach_both_native_formats():
    source = parse('''
@CHECKS("manual", verify=0)
GADGET G {
    R 0
    M 0
    CHECK M0
    ERROR(0.0) C0
    @METADATA(tools_loss={"site": "source"})
    LOSS(0.1) SE0 CE0 M0
}
PROGRAM Main { G() }
''')
    artifacts = transpile_program(source, "Main")
    compiled = static_jit_compiler(artifacts.library)
    for gadget in (artifacts.library.gadget_types[0].base, compiled.gadget_types[0]):
        assert annotations(gadget.loss_model.losses[0]) == {"tools_loss": {"site": "source"}}

def test_composed_boundary_ports_and_input_losses_preserve_annotations():
    source = parse('''
CODE C [[1,1]] { LOGICAL X0 Z0 }
GADGET Pass {
    INPUT C 0
    OUTPUT C 0
    @METADATA(tools_loss={"site": "input"})
    LOSS(IN0.L0) OUT0.L0
}
@METADATA(tools_type="composed")
COMPOSE Wrapped {
    @METADATA(tools_port="input")
    INPUT C 0
    Pass 0
    @METADATA(tools_port="output")
    OUTPUT C 0
}
''')
    library = build_jit_library(source, jobs=1)
    wrapped = next(item.base for item in library.gadget_types if item.base.name == "Wrapped")
    assert annotations(wrapped.inputs[0]) == {"tools_port": "input"}
    assert annotations(wrapped.outputs[0]) == {"tools_port": "output"}
    assert annotations(wrapped.loss_model.input_losses[0]) == {"tools_loss": {"site": "input"}}


@pytest.mark.parametrize("outer_annotations", [False, True])
def test_annotated_compose_ports_keep_effective_inner_and_outer_metadata(outer_annotations):
    from deq.transpiler.jit_annotate import annotate

    input_metadata = '@METADATA(tool="outer-in", outer=true)' if outer_annotations else ""
    output_metadata = '@METADATA(tool="outer-out", outer=true)' if outer_annotations else ""
    source = parse('''
CODE C [[1,1]] { LOGICAL X0 Z0 }
GADGET Pass {
    @METADATA(tool="inner-in", inner=true)
    @METADATA_OVERRIDE(loss_strategy="custom-input")
    INPUT C 0
    @METADATA(tool="inner-out", inner=true)
    @METADATA_OVERRIDE(loss_strategy="custom-output")
    OUTPUT C 0
}
COMPOSE Wrapped {
    ''' + input_metadata + '''
    INPUT C 0
    Pass 0
    ''' + output_metadata + '''
    OUTPUT C 0
}
COMPOSE Nested { INPUT C 0 Wrapped 0 OUTPUT C 0 }
''')
    expected_input = {"tool": "inner-in", "inner": True, "loss_strategy": "custom-input"}
    expected_output = {"tool": "inner-out", "inner": True, "loss_strategy": "custom-output"}
    if outer_annotations:
        expected_input.update(tool="outer-in", outer=True)
        expected_output.update(tool="outer-out", outer=True)
    for parsed in (source, parse(annotate(source, loss_model=NoLossModel()))):
        library = build_jit_library(parsed, jobs=1, loss_model=NoLossModel())
        for gadget in library.gadget_types:
            if gadget.base.name in ("Wrapped", "Nested"):
                assert annotations(gadget.base.inputs[0]) == expected_input
                assert annotations(gadget.base.outputs[0]) == expected_output


def test_inner_program_defaults_override_outer_loop_metadata():
    source = SOURCE.replace('@METADATA(tools_scope="call")', "")
    artifacts = transpile_program(parse(source), "Main")
    assert [
        annotations(item.gadget).get("tools_scope") for item in artifacts.library.program
    ] == ["inner", "definition", "inner", "definition", None]


def test_transformed_annotated_checks_are_rejected():
    source = parse('''
GADGET G {
    R 0
    M 0 0
    @METADATA(tools_check="custom parity")
    CHECK M0 M1
}
''')
    with pytest.raises(ValueError, match="annotated CHECK was transformed or removed"):
        build_jit_library(source, jobs=1, loss_model=NoLossModel())

def test_static_export_preserves_distinct_error_annotations():
    artifacts = transpile_program(parse('''
@CHECKS("manual", verify=0)
GADGET A { R 0 M 0 CHECK M0 @METADATA(label="a") ERROR(0.1) C0 }
@CHECKS("manual", verify=0)
GADGET B { R 0 M 0 CHECK M0 @METADATA(label="b") ERROR(0.1) C0 }
PROGRAM Main { REPEAT 2 { A() B() } }
'''), "Main")
    compiled = static_jit_compiler(artifacts.library)
    assert len(compiled.error_model_types) == 4
    labels = {model.etype: annotations(model.errors[0])["label"] for model in compiled.error_model_types}
    assert [
        labels[item.error_model.etype] for item in compiled.program
        if item.WhichOneof("create") == "error_model"
    ] == ["a", "b", "a", "b"]


@pytest.mark.parametrize("annotation", [
    '@METADATA', '@METADATA()', '@METADATA(""={})',
    '@METADATA(key=9007199254740993)',
    '@METADATA(key={"nested": 9007199254740993})',
    '@METADATA(key=9007199254740993.0)',
    '@METADATA(key={"nested": 1e999})',
    '@METADATA(key={"nested": 1e-999})',
    '@METADATA(key=1) @METADATA(key=2)',
    '@METADATA(key=1, key=2)',
])
def test_invalid_metadata_is_not_silently_discarded(annotation):
    with pytest.raises((ValueError, SyntaxError), match="METADATA"):
        parse(f"{annotation} GADGET G {{ R 0 M 0 }}")


@pytest.mark.parametrize("key", ["loss_strategy", "private_gadgets"])
@pytest.mark.parametrize("target", [
    "PROGRAM Main {}",
    "GADGET G { R 0 M 0 }",
    "CODE C [[1,1]] { LOGICAL X0 Z0 }",
])
def test_compiler_metadata_requires_explicit_override(key, target):
    with pytest.raises((ValueError, SyntaxError), match=f"{key}.*METADATA_OVERRIDE"):
        parse(f'@METADATA({key}="custom") {target}')


def test_constructed_ast_cannot_bypass_compiler_metadata_protection():
    import deqagram

    source = deqagram.parse('''
GADGET G { R 0 M 0 }
@METADATA(loss_strategy="custom")
PROGRAM Main { G() }
''')
    with pytest.raises(ValueError, match="loss_strategy.*METADATA_OVERRIDE"):
        transpile_program(source, "Main")


def test_explicit_metadata_override_reaches_native_formats_without_runtime_opt_in():
    from deq.cli.simulate import _resolve_jit_loss_config
    from deq.transpiler.jit_annotate import annotate

    source = parse('''
@METADATA(timing={})
@METADATA_OVERRIDE(loss_strategy="custom", private_gadgets=[])
GADGET G { R 0 M 0 }
@METADATA_OVERRIDE(loss_strategy="custom")
PROGRAM Main { G() }
''')
    for parsed in (source, parse(annotate(source, loss_model=NoLossModel()))):
        artifacts = transpile_program(parsed, "Main")
        compiled = static_jit_compiler(artifacts.library)
        expected = {"timing": {}, "loss_strategy": "custom", "private_gadgets": []}
        assert annotations(artifacts.library.gadget_types[0].base) == expected
        assert annotations(compiled.gadget_types[0]) == expected
        assert annotations(artifacts.library)["loss_strategy"] == "custom"
        assert annotations(compiled)["loss_strategy"] == "custom"
        with pytest.raises(ValueError, match="loss-strategy metadata must be an object"):
            _resolve_jit_loss_config(artifacts.library, None)


def test_metadata_override_survives_repeat_and_subprogram_inheritance():
    from deq.transpiler.jit_annotate import annotate

    source = parse('''
GADGET G { R 0 M 0 }
@METADATA_OVERRIDE(loss_strategy="definition")
PROGRAM Sub { G() }
PROGRAM Main {
    @METADATA_OVERRIDE(loss_strategy="loop", private_gadgets=["custom"])
    REPEAT 2 {
        @METADATA_OVERRIDE(loss_strategy="call")
        Sub()
        G()
    }
}
''')
    for parsed in (source, parse(annotate(source, loss_model=NoLossModel()))):
        library = transpile_program(parsed, "Main").library
        expected = [
            {"loss_strategy": value, "private_gadgets": ["custom"]}
            for value in ("call", "loop", "call", "loop")
        ]
        assert [annotations(item.gadget) for item in library.program] == expected
        assert [annotations(item.gadget) for item in static_jit_compiler(library).program
                if item.WhichOneof("create") == "gadget"] == expected


@pytest.mark.parametrize("annotation", [
    '@METADATA_OVERRIDE',
    '@METADATA_OVERRIDE(key=1) @METADATA(key=2)',
    '@METADATA_OVERRIDE(loss_strategy="a", loss_strategy="b")',
    '@METADATA_OVERRIDE(key=1e999)',
])
def test_invalid_metadata_override_is_not_ignored(annotation):
    with pytest.raises((ValueError, SyntaxError), match="METADATA"):
        parse(f"{annotation} GADGET G {{ R 0 M 0 }}")


def test_override_on_logical_observables_roundtrips():
    from deq.transpiler.jit_annotate import annotate

    source = parse('''
CODE C [[1,1]] { @METADATA_OVERRIDE(loss_strategy="custom") LOGICAL X0 Z0 }
''')
    for parsed in (source, parse(annotate(source, loss_model=NoLossModel()))):
        library = build_jit_library(parsed, jobs=1, loss_model=NoLossModel())
        assert all(annotations(item) == {"loss_strategy": "custom"}
                   for item in library.port_types[0].base.observables)


def test_unrelated_tool_metadata_remains_flat():
    artifacts = transpile_program(parse('''
@METADATA(timing={}, custom="value")
GADGET G { R 0 M 0 }
PROGRAM Main { G() }
'''), "Main")
    expected = {"timing": {}, "custom": "value"}
    compiled = static_jit_compiler(artifacts.library)
    assert annotations(artifacts.library.gadget_types[0].base) == expected
    assert annotations(compiled.gadget_types[0]) == expected


@pytest.mark.parametrize("source", [
    'GADGET G { @METADATA(key=1) H 0 }',
    'PROGRAM P { @METADATA(key=1) ASSERT_EQ 0 }',
    'PROGRAM P { @METADATA(key=1) INPUT C 0 }',
    'GADGET G { @METADATA(key=1) }',
    'PROGRAM P { @METADATA(key=1) VIRTUAL X0 0 }',
    'PROGRAM P { @METADATA(key=1) CONDITIONAL rec[-1] X0 0 }',
    'COMPOSE C { @METADATA(key=1) CONDITIONAL rec[-1] X0 0 }',
])
def test_metadata_requires_an_output_record(source):
    with pytest.raises((ValueError, SyntaxError), match="METADATA"):
        parse(source)


@pytest.mark.parametrize("annotation, message", [
    ("@METADATA(key=1)", "no output record"),
])
@pytest.mark.parametrize("statement", ["VIRTUAL X0 0", "CONDITIONAL rec[-1] X0 0"])
def test_deq_consumers_validate_correction_decorators(annotation, message, statement):
    import deqagram

    source = deqagram.parse(f"PROGRAM Main {{ {annotation} {statement} }}")
    with pytest.raises((ValueError, SyntaxError), match=message):
        transpile_program(source, "Main")


def test_nested_program_metadata_is_validated_before_lowering():
    import deqagram

    source = deqagram.parse('''
PROGRAM Sub { @METADATA(key=1) VIRTUAL X0 0 }
PROGRAM Main { Sub() }
''')
    with pytest.raises(SyntaxError, match="no output record"):
        transpile_program(source, "Main")


def test_public_metadata_validator_uses_explicit_context_recursively():
    from deqagram import Decorator, Instruction, KeywordArg, QubitTarget, RepeatBlock

    call = Instruction(
        name="M", targets=[QubitTarget(0)],
        decorators=[Decorator("METADATA", (KeywordArg("tools_record", {"label": "measurement"}),))],
        source_line=7,
    )
    body = (RepeatBlock(count=2, body=[call]),)
    validate_metadata(body, context="PROGRAM")
    validate_metadata(body, context="GADGET")
    with pytest.raises(SyntaxError, match=r"no output record on Instruction \(line 7\)"):
        validate_metadata(body, context="COMPOSE")
    call.name = "H"
    validate_metadata(body, context="PROGRAM")
    with pytest.raises(SyntaxError, match="no output record"):
        validate_metadata(body, context="GADGET")


def test_public_metadata_validator_checks_values_on_constructed_nodes():
    from decimal import Decimal
    from deqagram import Decorator, KeywordArg, ReadoutStatement

    readout = ReadoutStatement(
        decorators=[Decorator("METADATA", (KeywordArg("tools_record", Decimal("Infinity")),))]
    )
    with pytest.raises(ValueError, match="finite JSON-compatible"):
        validate_metadata([readout], context="GADGET")


@pytest.mark.parametrize("arguments", [
    '"key", "value"',
    '"key", {"nested": [true, null]}',
    '"key"',
    '"key", value=1',
    'key=1, "other", 2',
])
def test_positional_metadata_is_no_longer_supported(arguments):
    with pytest.raises(SyntaxError, match="only keyword arguments"):
        parse(f"@METADATA({arguments}) GADGET G {{ R 0 M 0 }}")


@pytest.mark.parametrize("source", [
    'GADGET G { @METADATA("old", "value") H 0 }',
    'GADGET G { R 0 M 0 } COMPOSE C { @METADATA("old", "value") G() }',
])
def test_ast_compilation_rejects_positional_metadata_before_lowering(source):
    import deqagram

    with pytest.raises(ValueError, match="only keyword arguments"):
        build_jit_library(deqagram.parse(source), jobs=1, loss_model=NoLossModel())


def test_grouped_and_stacked_metadata_preserve_keys_in_generated_files():
    from deq.transpiler.jit_annotate import annotate

    source = parse(r'''
@METADATA(key1="something", key2={"nested": [true, null, 1e-3]})
# @METADATA(disabled="not included")
@METADATA(tools_label="named", display_name="readable")
@METADATA(details={"escaped\"key": "value", "tools.label": "nested"})
PROGRAM Main {}
''')
    expected = {
        "key1": "something", "key2": {"nested": [True, None, 0.001]},
        "tools_label": "named", "display_name": "readable",
        "details": {'escaped"key': "value", "tools.label": "nested"},
    }
    for parsed in (source, parse(annotate(source, loss_model=NoLossModel()))):
        artifacts = transpile_program(parsed, "Main")
        compiled = static_jit_compiler(artifacts.library)
        assert {key: annotations(compiled)[key] for key in expected} == expected
        assert "disabled" not in annotations(compiled)
        assert annotations(compiled) == annotations(artifacts.library)


@pytest.mark.parametrize("body, decorator", [
    ("", ""),
    ("G()", '@METADATA(tool_owner="B", shared="program-B")'),
])
def test_recompile_replaces_only_owned_program_metadata(tmp_path: Path, body, decorator):
    from deq.cli.jit import jit_compile_program_to_file

    source = parse('''
@PRIVATE
GADGET Helper { R 0 M 0 }
GADGET G { R 0 M 0 }
@METADATA(tool_owner="A", shared="program-A", nullable=null, prior_null={"A": true}, edited="A", deleted="A")
@METADATA_OVERRIDE(loss_strategy="future", private_gadgets=["custom"])
PROGRAM A { G() G() }
''' + decorator + " PROGRAM B { " + body + " }")
    library = build_jit_library(source, jobs=1, loss_model=NoLossModel())
    library.metadata.update({
        "caller": {"keep": [1, None]}, "shared": "caller",
        "nullable": {"before": True}, "prior_null": None, "edited": "before", "deleted": "before",
    })
    fresh = jit_pb.JitLibrary.FromString(library.SerializeToString())
    jit_compile_program_to_file(library, source, str(tmp_path / "A.deq.jit"), program="A")
    assert annotations(library)["loss_strategy"] == "future"
    assert annotations(library)["tool_owner"] == "A"
    library = jit_pb.JitLibrary.FromString(library.SerializeToString())
    for candidate in (fresh, library):
        candidate.metadata.update({"edited": "caller-edit", "caller_added": False})
        del candidate.metadata["deleted"]
    jit_compile_program_to_file(library, source, str(tmp_path / "B.deq.jit"), program="B")
    jit_compile_program_to_file(fresh, source, str(tmp_path / "fresh.deq.jit"), program="B")
    assert annotations(library) == annotations(fresh)
    assert list(library.program) == list(fresh.program)
    assert annotations(library)["loss_strategy"] == {}
    assert annotations(library)["private_gadgets"] == ["Helper"]
    assert static_jit_compiler(library) == static_jit_compiler(fresh)
    jit_compile_program_to_file(library, source, str(tmp_path / "again.deq.jit"), program="B")
    assert library == fresh


def test_recompile_keeps_untracked_library_metadata():
    from deq.cli.jit import compile_program_for_jit

    library = jit_pb.JitLibrary(metadata={"tool_owner": "caller", "nullable": None})
    compile_program_for_jit(library, parse("PROGRAM B {}").definitions[0])
    assert annotations(library) == {"tool_owner": "caller", "nullable": None}


@pytest.mark.parametrize("body", ["", "G()"])
@pytest.mark.parametrize("override", [False, True])
def test_simulate_jit_reuse_matches_fresh_program(tmp_path: Path, monkeypatch, body, override):
    from deq.cli.jit import jit_compile_program_to_file

    text = '''
GADGET G { R 0 M 0 }
@METADATA(tool_owner="A")
''' + ('@METADATA_OVERRIDE(loss_strategy="future")' if override else "") + '''
PROGRAM A { G() G() }
PROGRAM B { ''' + body + ''' }
'''
    source = tmp_path / "source.deq"
    source.write_text(text)
    parsed = parse(text)
    library = build_jit_library(parsed, jobs=1, loss_model=NoLossModel())
    precompiled = tmp_path / "A.deq.jit"
    jit_compile_program_to_file(library, parsed, str(precompiled), program="A")
    loss_configs = []

    def run_batch(*args, **kwargs):
        loss_configs.append(kwargs["loss_config"])
        return {"shots": 1, "logical_errors": 0}

    monkeypatch.setattr("deq.cli.simulate._run_batch", run_batch)
    for name, jit in (("fresh", None), ("reused", str(precompiled))):
        simulate__ler(
            str(source), program="B", jit=jit, save=str(tmp_path / name),
            shots=1, errors=1, jobs=1, batch_size=1, simulator="static", loss_model="none",
        )
    fresh = jit_pb.JitLibrary.FromString((tmp_path / "fresh/B.deq.jit").read_bytes())
    reused = jit_pb.JitLibrary.FromString((tmp_path / "reused/B.deq.jit").read_bytes())
    assert (annotations(reused), list(reused.program)) == (annotations(fresh), list(fresh.program))
    assert pb.Library.FromString((tmp_path / "fresh/B.deq.bin").read_bytes()) == pb.Library.FromString(
        (tmp_path / "reused/B.deq.bin").read_bytes()
    )
    assert loss_configs == [{}, {}]


def test_simulate_rejects_active_unsupported_program_override(tmp_path: Path, monkeypatch):
    source = tmp_path / "source.deq"
    source.write_text('''
GADGET G { R 0 M 0 }
@METADATA_OVERRIDE(loss_strategy="future")
PROGRAM Main { G() }
''')
    monkeypatch.setattr("deq.cli.simulate._run_batch", lambda *args, **kwargs: {"shots": 1, "logical_errors": 0})
    with pytest.raises(ValueError, match="loss-strategy metadata must be an object"):
        simulate__ler(
            str(source), program="Main", save=str(tmp_path / "output"),
            shots=1, errors=1, jobs=1, batch_size=1, loss_model="none",
        )
