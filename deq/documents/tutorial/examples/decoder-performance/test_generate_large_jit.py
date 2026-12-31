from pathlib import Path
import gzip
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "jit-basics"))

import deq.proto.deq_jit_pb2 as jit_pb
from generate_large_jit import TEMPLATE_LAYERS, write_program
from lattice_surgery import compile_case

SETTINGS = dict(
    distance=3, probability=1e-3, basis="Z", seed=11, export_physical=False, block_seconds=0.07, circuit="ladder"
)


@pytest.mark.parametrize("width,compress", [(5, True), (6, False)])
def test_periodic_extension_equals_direct_compilation(tmp_path: Path, width: int, compress: bool) -> None:
    template = tmp_path / "template"
    compile_case(template, width=width, layers=TEMPLATE_LAYERS, **SETTINGS)
    for layers in (TEMPLATE_LAYERS, TEMPLATE_LAYERS + 1, TEMPLATE_LAYERS + 6):
        expected_directory = tmp_path / f"direct-{layers}"
        compile_case(expected_directory, width=width, layers=layers, **SETTINGS)
        expected = jit_pb.JitLibrary.FromString((expected_directory / "circuit.deq.jit").read_bytes())
        generated_path = tmp_path / f"generated-{layers}.deq.jit"
        summary = write_program(template, layers, generated_path, jobs=2, compress=compress)
        data = generated_path.read_bytes()
        if compress:
            data = gzip.decompress(data)
        assert summary["uncompressed_bytes"] == len(data)
        generated = jit_pb.JitLibrary.FromString(data)
        assert list(generated.program) == list(expected.program)
        del generated.program[:]
        del expected.program[:]
        assert generated == expected
        assert summary["gadgets"] == len(list(jit_pb.JitLibrary.FromString((expected_directory / "circuit.deq.jit").read_bytes()).program))


def test_programs_must_be_at_least_as_deep_as_the_template(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=f"at least {TEMPLATE_LAYERS}"):
        write_program(tmp_path, TEMPLATE_LAYERS - 1, tmp_path / "out.deq.jit", jobs=1)


def _static_triples(library) -> tuple[dict, list]:
    triples: dict[int, list] = {}
    for instruction in library.program:
        kind = instruction.WhichOneof("create")
        value = getattr(instruction, kind)
        gid = {"gadget": "gid", "check_model": "cid", "error_model": "eid"}[kind]
        triples.setdefault(getattr(value, gid), {})[kind] = value
    del library.program[:]
    return triples, library


@pytest.mark.parametrize("use_3aux,feedforward", [(False, True), (True, True), (True, False)])
def test_static_periodic_extension_equals_direct_static_compilation(
    tmp_path: Path, use_3aux: bool, feedforward: bool
) -> None:
    import deq.proto.deq_bin_pb2 as bin_pb
    from deq.compiler.jit_compiler import static_jit_compiler

    settings = {
        **SETTINGS, "use_3aux": use_3aux, "noise": "measurement" if use_3aux else "circuit", "feedforward": feedforward
    }
    template = tmp_path / "template"
    compile_case(template, width=5, layers=TEMPLATE_LAYERS, **settings)
    for layers in (TEMPLATE_LAYERS, TEMPLATE_LAYERS + 3):
        expected_directory = tmp_path / f"direct-{layers}"
        compile_case(expected_directory, width=5, layers=layers, **settings)
        direct = jit_pb.JitLibrary.FromString((expected_directory / "circuit.deq.jit").read_bytes())
        expected_triples, expected = _static_triples(static_jit_compiler(direct, compact=True))
        generated_path = tmp_path / f"generated-{layers}.deq.bin.gz"
        write_program(template, layers, generated_path, jobs=2, static=True)
        generated_library = bin_pb.Library.FromString(gzip.decompress(generated_path.read_bytes()))
        order = [instruction.WhichOneof("create") for instruction in generated_library.program]
        assert order == ["gadget", "check_model", "error_model"] * len(expected_triples)
        generated_triples, generated = _static_triples(generated_library)
        assert generated_triples == expected_triples
        assert generated == expected


def test_random_periodic_extension_equals_direct_compilation(tmp_path: Path) -> None:
    import deq.proto.deq_bin_pb2 as bin_pb
    from deq.compiler.jit_compiler import static_jit_compiler
    from generate_large_jit import template_layers
    from lattice_surgery import RandomLayers

    random_layers = RandomLayers(period=3, pair_probability=0.6, reset_probability=0.4)
    settings = {
        **SETTINGS, "circuit": "random", "use_3aux": True, "noise": "measurement", "feedforward": False,
        "random_layers": random_layers,
    }
    template = tmp_path / "template"
    compile_case(template, width=5, layers=template_layers(random_layers.period), **settings)
    layers = template_layers(random_layers.period) + 2 * random_layers.period
    direct = tmp_path / "direct"
    configuration = compile_case(direct, width=5, layers=layers, **settings)
    expected = jit_pb.JitLibrary.FromString((direct / "circuit.deq.jit").read_bytes())
    summary = write_program(template, layers, tmp_path / "generated.deq.jit", jobs=2, compress=False)
    generated = jit_pb.JitLibrary.FromString((tmp_path / "generated.deq.jit").read_bytes())
    assert list(generated.program) == list(expected.program)
    assert summary["merges"] == configuration["merge_count"]
    assert summary["random_layers"] == vars(random_layers)
    expected_triples, _ = _static_triples(static_jit_compiler(expected, compact=True))
    write_program(template, layers, tmp_path / "generated.deq.bin.gz", jobs=2, static=True)
    generated_static = bin_pb.Library.FromString(gzip.decompress((tmp_path / "generated.deq.bin.gz").read_bytes()))
    assert _static_triples(generated_static)[0] == expected_triples
    with pytest.raises(ValueError, match="multiple of 3"):
        write_program(template, layers + 1, tmp_path / "uneven.deq.jit", jobs=1, compress=False)
