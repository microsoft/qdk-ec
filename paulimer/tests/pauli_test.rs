use core::fmt;
use std::collections::HashSet;
use std::str::FromStr;

use binar::vec::{AlignedBitVec, AlignedBitViewMut as MutableBitView};
use binar::{BitVec, Bitwise, BitwiseMut, IndexSet};
use paulimer::StringLayout::{Dense, Sparse};
use paulimer::StringNotation::{Ascii, Tex, Unicode};
use paulimer::core::{x, y, z};
use paulimer::pauli::{
    DensePauli, DensePauliProjective, Pauli, PauliBinaryOps, PauliMutable, PauliUnitary, Phase, SparsePauli,
    SparsePauliProjective, apply_root_y, are_the_same_group_up_to_phases, commutes_with, generic::PhaseExponent,
    indexed_anti_commutators_of, indexed_commutators_of,
};
use proptest::prelude::*;

proptest! {
    #[test]
    fn from_bits(pauli in arbitrary_pauli(1000)) {
        let from_bits = PauliUnitary::from_bits(pauli.x_bits().clone(), pauli.z_bits().clone(), pauli.xz_phase_exponent());
        assert_eq!(pauli.x_bits(), from_bits.x_bits());
        assert_eq!(pauli.z_bits(), from_bits.z_bits());
        assert_eq!(pauli.xz_phase_exponent(), from_bits.xz_phase_exponent());
        assert_eq!(pauli, from_bits);
    }

    #[test]
    fn from_references(pauli in arbitrary_pauli(1000)) {
        let from_reference = PauliUnitary::from_bits(pauli.x_bits().as_slice(), pauli.z_bits().as_slice(), pauli.xz_phase_exponent());
        assert_eq!(pauli.x_bits(), from_reference.x_bits());
        assert_eq!(pauli.z_bits(), from_reference.z_bits());
        assert_eq!(pauli.xz_phase_exponent(), from_reference.xz_phase_exponent());
        assert_eq!(pauli, from_reference);
    }

    #[test]
    fn is_hermitian(pauli in arbitrary_pauli(1000)) {
        let square = pauli.clone() * &pauli;
        let expect_hermitian = square.xz_phase_exponent().value() == 0;
        assert_eq!(pauli.is_order_two(), expect_hermitian);
    }

    #[test]
    fn apply_root_y_preserves_local_identity((mut pauli, index) in pauli_with_local_identity()) {
        let expected = pauli.clone();
        apply_root_y(&mut pauli, index);
        prop_assert_eq!(pauli, expected);
    }

    #[test]
    fn mul_assign_right_x_matches_general_multiplication(
        (mut pauli, index) in pauli_with_local_bits(None, None)
    ) {
        let mut x_bits = vec![false; pauli.x_bits().len()];
        x_bits[index] = true;
        let x = PauliUnitary::from_bits(x_bits, vec![false; pauli.z_bits().len()], 0u8);
        let mut expected = pauli.clone();
        expected.mul_assign_right(&x);

        pauli.mul_assign_right_x(index);

        prop_assert_eq!(pauli, expected);
    }

    #[test]
    fn mul_assign_left_z_matches_general_multiplication(
        (mut pauli, index) in pauli_with_local_bits(None, None)
    ) {
        let mut z_bits = vec![false; pauli.z_bits().len()];
        z_bits[index] = true;
        let z = PauliUnitary::from_bits(vec![false; pauli.x_bits().len()], z_bits, 0u8);
        let mut expected = pauli.clone();
        expected.mul_assign_left(&z);

        pauli.mul_assign_left_z(index);

        prop_assert_eq!(pauli, expected);
    }

    #[test]
    fn commutes_with_matches_explicit_commutator((left, right) in equal_length_paulis(1)) {
        let leftright = left.clone() * &right;
        let rightleft = right.clone() * &left;
        let expect_commutes_with = leftright == rightleft;
        assert_eq!(commutes_with(&left,&right), expect_commutes_with);
    }

    #[test]
    fn cayley_table(length in 1..1000usize, mut index in 0..999usize) {
        index %= length;
        let zeros = vec![false; length];
        let mut bits = zeros.clone();
        bits[index] = true;
        let identity = PauliUnitary::from_bits(zeros.clone(), zeros.clone(), 0u8);
        let i = &PauliUnitary::from_bits(zeros.clone(), zeros.clone(), 1u8);
        let neg = &PauliUnitary::from_bits(zeros.clone(), zeros.clone(), 2u8);
        let x = &PauliUnitary::from_bits(bits.clone(), zeros.clone(), 0u8);
        let z = &PauliUnitary::from_bits(zeros.clone(), bits.clone(), 0u8);
        let y = &PauliUnitary::from_bits(bits.clone(), bits.clone(), 1u8);

        assert_eq!(x.clone() * x, identity);
        assert_eq!(y.clone() * y, identity);
        assert_eq!(z.clone() * z, identity);

        assert_eq!(x * x, identity);
        assert_eq!(y * y, identity);
        assert_eq!(z * z, identity);

        assert_eq!(z.clone() * x, y.clone() * i);
        assert_eq!(x.clone() * z, y.clone() * i * neg);
        assert_eq!(y.clone() * z, x.clone() * i);
        assert_eq!(z.clone() * y, x.clone() * i * neg);
        assert_eq!(x.clone() * y, z.clone() * i);
        assert_eq!(y.clone() * x, z.clone() * i * neg);

        assert_eq!(z * x, i * y );
        assert_eq!(x * z, -i * y );
        assert_eq!(y * z, i * x);
        assert_eq!(z * y, -i * x);
        assert_eq!(x * y, i * z );
        assert_eq!(y * x, -i * z);

        assert_eq!(i * x * z, y);
    }

    #[test]
    fn unsigned_int_paulis(index in 0..32usize) {
        let one_bit = 1u32 << index;
        let zero_bit = 0u32;
        let x = &PauliUnitary::from_bits(one_bit, zero_bit, 0u8);
        let z = &PauliUnitary::from_bits(zero_bit, one_bit, 0u8);
        let y = &PauliUnitary::from_bits(one_bit, one_bit, 1u8);
        let i = &PauliUnitary::from_bits(zero_bit, zero_bit, 1u8);
        assert_eq!(i * x * z, y);
    }

    #[test]
    fn mul_assign((mut left, right) in equal_length_paulis(1000)) {
        let product = left.clone() * &right;
        left *= &right;
        assert_eq!(left, product);
    }

    #[test]
    fn mul_assign_phase(mut pauli in arbitrary_pauli(1000), raw_exponent in 0..4u8) {
        let original = pauli.clone();
        let exponent = raw_exponent;
        pauli *= Phase::from_exponent(exponent);
        assert_eq!(original.x_bits(), pauli.x_bits());
        assert_eq!(original.z_bits(), pauli.z_bits());
        assert_eq!(
            original.xz_phase_exponent().raw_value().wrapping_add(exponent) % 4u8,
            pauli.xz_phase_exponent().value()
        );
    }

    #[test]
    fn format_round_trip(pauli in arbitrary_pauli(50)) {
        let str_dense = format!("{pauli}");
        let str_sparse = format!("{pauli:#}");
        test_round_trip::<SparsePauli>(&str_dense, &str_sparse, true);
        test_round_trip::<DensePauli>(&str_dense, &str_sparse, true);
        test_round_trip::<SparsePauliProjective>(&str_dense, &str_sparse, false);
        test_round_trip::<DensePauliProjective>(&str_dense, &str_sparse, false);
    }

    #[test]
    fn left_multiply((left, right) in equal_length_paulis(1000)) {
        let right_product = left.clone() * &right;
        let left_product = &left * right;
        assert_eq!(right_product, left_product);
    }

    #[test]
    fn test_pauli_unitary_hash_consistency(mut pauli in arbitrary_pauli(50), phase_offset in 1..20u8) {

        let original_pauli = pauli.clone();

        let original_phase = pauli.xz_phase_exponent().value();
        let equivalent_phase = original_phase.wrapping_add(phase_offset * 4);
        pauli.assign_phase_exp(equivalent_phase);

        prop_assert_eq!(&original_pauli, &pauli);

        let mut set = HashSet::new();
        set.insert(original_pauli.clone());
        set.insert(pauli.clone());
        prop_assert_eq!(set.len(), 1);
    }

}

prop_compose! {
   fn arbitrary_pauli(max_dimension: usize)(dimension in 0..max_dimension) -> PauliUnitary<Vec<bool>, u8>{
        arbitrary_pauli_of_length(dimension)
   }
}
prop_compose! {
   fn equal_length_paulis(max_dimension: usize)(dimension in 0..max_dimension) -> (PauliUnitary<Vec<bool>, u8>, PauliUnitary<Vec<bool>, u8>){
        (arbitrary_pauli_of_length(dimension), arbitrary_pauli_of_length(dimension))
   }
}

fn arbitrary_pauli_of_length(length: usize) -> PauliUnitary<Vec<bool>, u8> {
    paulimer::pauli::pauli_random(length, &mut rand::rng())
}

fn pauli_with_local_identity() -> impl Strategy<Value = (PauliUnitary<Vec<bool>, u8>, usize)> {
    pauli_with_local_bits(Some(false), Some(false))
}

fn pauli_with_local_bits(
    local_x: Option<bool>,
    local_z: Option<bool>,
) -> impl Strategy<Value = (PauliUnitary<Vec<bool>, u8>, usize)> {
    (1usize..100).prop_flat_map(move |length| {
        (
            prop::collection::vec(any::<bool>(), length),
            prop::collection::vec(any::<bool>(), length),
            0u8..4,
            0..length,
        )
            .prop_map(move |(mut x_bits, mut z_bits, phase, index)| {
                if let Some(local_x) = local_x {
                    x_bits[index] = local_x;
                }
                if let Some(local_z) = local_z {
                    z_bits[index] = local_z;
                }
                (PauliUnitary::from_bits(x_bits, z_bits, phase), index)
            })
    })
}

#[test]
fn pauli_product_test() {
    let target: DensePauli = [z(0), z(1)].into();
    let preimage: DensePauli = [x(0)].into();
    let mut phase = preimage.xz_phase_exponent().raw_value();

    let (mut x_bits, mut z_bits) = preimage.to_xz_bits();
    let mut preimage_view =
        PauliUnitary::<MutableBitView, &mut u8>::from_bits(x_bits.as_view_mut(), z_bits.as_view_mut(), &mut phase);

    let control: DensePauli = [y(0), x(1)].into();
    let preimage_r: DensePauli = [-y(1)].into();
    preimage_view.mul_assign_right(&target);
    println!("{preimage_view}");
    preimage_view.mul_assign_left(&control);
    assert_eq!(preimage_view, preimage_r);
}

fn test_round_trip<PauliLike: Pauli + FromStr<Err: fmt::Debug> + Eq + fmt::Debug + fmt::Display>(
    str_dense: &str,
    str_sparse: &str,
    with_phases: bool,
) {
    let pauli1 = str_dense.parse::<PauliLike>().expect(str_dense);
    let pauli2 = str_sparse.parse::<PauliLike>().expect(str_sparse);
    assert_eq!(pauli1, pauli2);

    let str_dense_1 = format!("{pauli1}");
    let str_sparse_1 = format!("{pauli1:#}");

    let str_dense_2 = format!("{pauli2}");
    let str_sparse_2 = format!("{pauli2:#}");

    assert_eq!(str_dense_2, str_dense_1);
    assert_eq!(str_sparse_2, str_sparse_1);

    if with_phases {
        assert_eq!(str_dense, str_dense_2);
        assert_eq!(str_sparse, str_sparse_2);
    }

    let pauli3 = str_dense_2.parse::<PauliLike>().expect(str_dense);
    let pauli4 = str_sparse_2.parse::<PauliLike>().expect(str_sparse);
    assert_eq!(pauli1, pauli3);
    assert_eq!(pauli1, pauli4);
}

#[test]
#[allow(clippy::missing_panics_doc)]
fn xyz_phase_test() {
    let positive_xyz_exp_examples = ["I", "Y", "XY", "YZ", "XZ", "XYZ", "YY", "YYY"];
    let prefix_phase_exp_pair = [("", 0u8), ("i", 1u8), ("-", 2u8), ("-i", 3u8)];
    for s in positive_xyz_exp_examples {
        for (prefix, expected_exp) in prefix_phase_exp_pair {
            let pauli = SparsePauli::from_str(&format!("{prefix}{s}")).unwrap();
            assert_eq!(
                pauli.xyz_phase_exponent(),
                expected_exp,
                "Pauli {prefix}{s} should have xyz phase exponent {expected_exp}"
            );
        }
    }
}

proptest! {
    #[test]
    fn to_string_with_round_trip(pauli in arbitrary_pauli(50)) {
        let combos: Vec<(&str, String)> = vec![
            ("dense+unicode", pauli.to_string()),
            ("dense+ascii", pauli.to_string_with(Dense, Ascii)),
            ("sparse+unicode", pauli.to_string_with(Sparse, Unicode)),
            ("sparse+ascii", pauli.to_string_with(Sparse, Ascii)),
        ];
        for (label, string) in &combos {
            let parsed_dense: DensePauli = string.parse().unwrap();
            let parsed_sparse: SparsePauli = string.parse().unwrap();

            let (rt_dense, rt_sparse) = match *label {
                "dense+unicode" => (parsed_dense.to_string(), parsed_sparse.to_string()),
                "dense+ascii" => (parsed_dense.to_string_with(Dense, Ascii), parsed_sparse.to_string_with(Dense, Ascii)),
                "sparse+unicode" => (parsed_dense.to_string_with(Sparse, Unicode), parsed_sparse.to_string_with(Sparse, Unicode)),
                "sparse+ascii" => (parsed_dense.to_string_with(Sparse, Ascii), parsed_sparse.to_string_with(Sparse, Ascii)),
                _ => unreachable!(),
            };
            prop_assert_eq!(string, &rt_dense, "DensePauli {}", label);
            prop_assert_eq!(string, &rt_sparse, "SparsePauli {}", label);
        }
    }

    #[test]
    fn ascii_and_unicode_parse_to_same_pauli(pauli in arbitrary_pauli(50)) {
        let dense_ascii = pauli.to_string_with(Dense, Ascii);
        let dense_unicode = pauli.to_string();
        let from_dense_ascii: DensePauli = dense_ascii.parse().unwrap();
        let from_dense_unicode: DensePauli = dense_unicode.parse().unwrap();
        prop_assert_eq!(&from_dense_ascii, &from_dense_unicode, "dense layout");

        let sparse_ascii = pauli.to_string_with(Sparse, Ascii);
        let sparse_unicode = pauli.to_string_with(Sparse, Unicode);
        let from_sparse_ascii: DensePauli = sparse_ascii.parse().unwrap();
        let from_sparse_unicode: DensePauli = sparse_unicode.parse().unwrap();
        prop_assert_eq!(&from_sparse_ascii, &from_sparse_unicode, "sparse layout");
    }

    #[test]
    fn sparse_and_dense_parse_to_same_pauli(pauli in arbitrary_pauli(50)) {
        let sparse = pauli.to_string_with(Sparse, Ascii);
        let dense = pauli.to_string_with(Dense, Ascii);
        let from_sparse: DensePauli = sparse.parse().unwrap();
        let from_dense: DensePauli = dense.parse().unwrap();
        prop_assert_eq!(&from_sparse, &from_dense);
    }

    #[test]
    fn projective_string_methods_omit_phase(pauli in arbitrary_projective_pauli(50)) {
        let combos = [
            pauli.to_string(),
            pauli.to_string_with(Dense, Ascii),
            pauli.to_string_with(Sparse, Unicode),
            pauli.to_string_with(Sparse, Ascii),
        ];
        let phase_prefixes = ["+", "-", "i", "-i", "𝑖", "-𝑖"];
        for string in &combos {
            for prefix in phase_prefixes {
                prop_assert!(
                    !string.starts_with(prefix),
                    "unexpected prefix {:?} in {:?}",
                    prefix, string
                );
            }
        }
    }
}

#[test]
#[allow(clippy::similar_names)]
fn pauli_weight_test() {
    let pauli_strings = ["I", "X", "Y", "Z", "XX", "XY", "XZ", "YY", "YZ", "ZZ", "XYZ"];
    for pauli_string in pauli_strings {
        let pauli = SparsePauli::from_str(pauli_string).unwrap();
        let x_weight = pauli.x_weight();
        let y_weight = pauli.y_weight();
        let z_weight = pauli.z_weight();
        let formatted = format!("{pauli}");
        let count_x = formatted.matches('X').count();
        let count_y = formatted.matches('Y').count();
        let count_z = formatted.matches('Z').count();
        assert_eq!(x_weight, count_x, "Pauli {pauli_string} should have x_weight {count_x}");
        assert_eq!(y_weight, count_y, "Pauli {pauli_string} should have y_weight {count_y}");
        assert_eq!(z_weight, count_z, "Pauli {pauli_string} should have z_weight {count_z}");
    }
}

#[test]
fn sparse_parsing_with_large_qubit_index() {
    let pauli: DensePauli = "X_512".parse().unwrap();
    assert!(pauli.size() >= 513);

    let pauli: DensePauli = "X_0Z_1023".parse().unwrap();
    assert!(pauli.size() >= 1024);
}

#[test]
fn sparse_parsing_rejects_digits_without_a_pauli() {
    for invalid_pauli in ["00", "0X0"] {
        assert!(invalid_pauli.parse::<DensePauli>().is_err());
        assert!(invalid_pauli.parse::<SparsePauli>().is_err());
    }
}

prop_compose! {
    fn arbitrary_projective_pauli(max_dimension: usize)(dimension in 0..max_dimension) -> DensePauliProjective {
        let pauli = arbitrary_pauli_of_length(dimension);
        let (x_bits, z_bits) = pauli.to_xz_bits();
        let zero_phase = PauliUnitary::from_bits(x_bits, z_bits, 0u8);
        DensePauliProjective::from_str(
            &zero_phase.to_string_with(Sparse, Ascii),
        ).unwrap()
    }
}

#[test]
fn dense_pauli_to_string_identity() {
    let pauli: DensePauli = "I".parse().unwrap();
    assert_eq!(pauli.to_string_with(Sparse, Ascii), "I");
    assert_eq!(pauli.to_string_with(Dense, Ascii), "I");
    assert_eq!(pauli.to_string_with(Sparse, Unicode), "I");
    assert_eq!(pauli.to_string(), "I");
}

#[test]
fn dense_pauli_to_string_single_qubit() {
    let x: DensePauli = "X".parse().unwrap();
    assert_eq!(x.to_string_with(Sparse, Ascii), "X_0");
    assert_eq!(x.to_string_with(Sparse, Unicode), "X₀");
    assert_eq!(x.to_string_with(Dense, Ascii), "X");
    assert_eq!(x.to_string(), "X");

    let y: DensePauli = "Y".parse().unwrap();
    assert_eq!(y.to_string_with(Sparse, Ascii), "Y_0");
    assert_eq!(y.to_string_with(Sparse, Unicode), "Y₀");
    assert_eq!(y.to_string_with(Dense, Ascii), "Y");
    assert_eq!(y.to_string(), "Y");

    let z: DensePauli = "Z".parse().unwrap();
    assert_eq!(z.to_string_with(Sparse, Ascii), "Z_0");
    assert_eq!(z.to_string_with(Sparse, Unicode), "Z₀");
    assert_eq!(z.to_string_with(Dense, Ascii), "Z");
    assert_eq!(z.to_string(), "Z");
}

#[test]
fn dense_pauli_to_string_with_phase() {
    let neg_x: DensePauli = "-X".parse().unwrap();
    assert_eq!(neg_x.to_string_with(Sparse, Ascii), "-X_0");
    assert_eq!(neg_x.to_string_with(Sparse, Unicode), "-X₀");
    assert_eq!(neg_x.to_string_with(Dense, Ascii), "-X");
    assert_eq!(neg_x.to_string(), "-X");

    let iy: DensePauli = "iY".parse().unwrap();
    assert_eq!(iy.to_string_with(Sparse, Ascii), "iY_0");
    assert_eq!(iy.to_string_with(Sparse, Unicode), "𝑖Y₀");
    assert_eq!(iy.to_string_with(Dense, Ascii), "iY");
    assert_eq!(iy.to_string(), "𝑖Y");

    let neg_iz: DensePauli = "-iZ".parse().unwrap();
    assert_eq!(neg_iz.to_string_with(Sparse, Ascii), "-iZ_0");
    assert_eq!(neg_iz.to_string_with(Sparse, Unicode), "-𝑖Z₀");
    assert_eq!(neg_iz.to_string_with(Dense, Ascii), "-iZ");
    assert_eq!(neg_iz.to_string(), "-𝑖Z");
}

#[test]
fn dense_pauli_to_string_multi_qubit() {
    let xyz: DensePauli = "XYZ".parse().unwrap();
    assert_eq!(xyz.to_string_with(Sparse, Ascii), "X_0 Y_1 Z_2");
    assert_eq!(xyz.to_string_with(Sparse, Unicode), "X₀Y₁Z₂");
    assert_eq!(xyz.to_string_with(Dense, Ascii), "XYZ");
    assert_eq!(xyz.to_string(), "XYZ");
}

#[test]
fn dense_pauli_to_string_sparse_skips_identities() {
    let xiz: DensePauli = "XIZ".parse().unwrap();
    assert_eq!(xiz.to_string_with(Sparse, Ascii), "X_0 Z_2");
    assert_eq!(xiz.to_string_with(Sparse, Unicode), "X₀Z₂");
    assert_eq!(xiz.to_string_with(Dense, Ascii), "XIZ");
    assert_eq!(xiz.to_string(), "XIZ");
}

#[test]
fn projective_pauli_to_string_no_phase() {
    let pauli: DensePauliProjective = "XYZ".parse().unwrap();
    assert_eq!(pauli.to_string_with(Sparse, Ascii), "X_0 Y_1 Z_2");
    assert_eq!(pauli.to_string_with(Sparse, Unicode), "X₀Y₁Z₂");
    assert_eq!(pauli.to_string_with(Dense, Ascii), "XYZ");
    assert_eq!(pauli.to_string(), "XYZ");

    let identity: DensePauliProjective = "I".parse().unwrap();
    assert_eq!(identity.to_string_with(Sparse, Ascii), "I");
    assert_eq!(identity.to_string_with(Dense, Ascii), "I");
}

#[test]
fn pauli_tex_notation() {
    let pauli: DensePauli = "XYZ".parse().unwrap();
    assert_eq!(pauli.to_string_with(Dense, Tex), "XYZ");
    assert_eq!(pauli.to_string_with(Sparse, Tex), "X_{0} Y_{1} Z_{2}");

    let xiz: DensePauli = "XIZ".parse().unwrap();
    assert_eq!(xiz.to_string_with(Sparse, Tex), "X_{0} Z_{2}");

    let neg_ix: DensePauli = "-iX".parse().unwrap();
    assert_eq!(neg_ix.to_string_with(Dense, Tex), "-\\mathrm{i}X");
    assert_eq!(neg_ix.to_string_with(Sparse, Tex), "-\\mathrm{i}X_{0}");

    let identity: DensePauli = "I".parse().unwrap();
    assert_eq!(identity.to_string_with(Dense, Tex), "I");
}

#[test]
fn indexed_anti_commutators_of_known() {
    let x: DensePauli = "X".parse().unwrap();
    let z: DensePauli = "Z".parse().unwrap();
    let y: DensePauli = "Y".parse().unwrap();
    let i: DensePauli = "I".parse().unwrap();

    let paulis = vec![x.clone(), z.clone(), y.clone(), i.clone()];
    let result = indexed_anti_commutators_of(&x, &paulis);
    assert!(result.index(1)); // Z
    assert!(result.index(2)); // Y
    assert!(!result.index(0)); // X commutes with X
    assert!(!result.index(3)); // I commutes with everything
}

#[test]
fn indexed_anti_commutators_of_empty() {
    let x: DensePauli = "X".parse().unwrap();
    let empty: Vec<DensePauli> = vec![];
    let result = indexed_anti_commutators_of(&x, &empty);
    assert_eq!(result.weight(), 0);
}

#[test]
fn indexed_commutators_of_known() {
    let x: DensePauli = "X".parse().unwrap();
    let z: DensePauli = "Z".parse().unwrap();
    let y: DensePauli = "Y".parse().unwrap();
    let i: DensePauli = "I".parse().unwrap();

    let paulis = vec![x.clone(), z.clone(), y.clone(), i.clone()];
    let result = indexed_commutators_of(&x, &paulis);
    assert!(result.index(0)); // X commutes with X
    assert!(result.index(3)); // I commutes with everything
    assert!(!result.index(1)); // Z anticommutes with X
    assert!(!result.index(2)); // Y anticommutes with X
}

#[test]
fn indexed_commutators_of_empty() {
    let x: DensePauli = "X".parse().unwrap();
    let empty: Vec<DensePauli> = vec![];
    let result = indexed_commutators_of(&x, &empty);
    assert_eq!(result.weight(), 0);
}

fn dense_paulis(strings: &[&str]) -> Vec<DensePauli> {
    strings.iter().map(|string| string.parse().unwrap()).collect()
}

#[test]
fn different_generators_of_the_same_group_are_the_same_group_up_to_phases() {
    let generators = dense_paulis(&["XX", "ZZ"]);
    let other_generators = dense_paulis(&["XX", "YY"]);
    assert!(are_the_same_group_up_to_phases(&generators, &other_generators));
}

#[test]
fn groups_of_equal_rank_with_different_elements_differ() {
    let generators = dense_paulis(&["XX", "ZZ"]);
    let other_generators = dense_paulis(&["XX", "ZI"]);
    assert!(!are_the_same_group_up_to_phases(&generators, &other_generators));
}

#[test]
fn a_subgroup_is_not_the_same_group() {
    let generators = dense_paulis(&["XX", "ZZ"]);
    let subgroup = dense_paulis(&["XX"]);
    assert!(!are_the_same_group_up_to_phases(&generators, &subgroup));
    assert!(!are_the_same_group_up_to_phases(&subgroup, &generators));
}

#[test]
fn pauli_tensor_batch_couplings_across_threshold() {
    use binar::BitwisePair;
    use paulimer::pauli::{PauliTensorBatch, anti_commutes_with, as_sparse, pauli_random};

    let num_qubits = 24;
    let mut rng = rand::rng();
    for batch_size in [8usize, 136] {
        let dense_paulis: Vec<DensePauli> = (0..batch_size).map(|_| pauli_random(num_qubits, &mut rng)).collect();
        let sparse_paulis: Vec<SparsePauli> = dense_paulis.iter().map(as_sparse).collect();

        let batch_dense = PauliTensorBatch::from_dense(&dense_paulis, num_qubits);
        let batch_sparse = PauliTensorBatch::from_sparse(&sparse_paulis, num_qubits);
        assert_eq!(batch_dense, batch_sparse);

        let self_ac = batch_dense.self_anti_commutation_matrix();
        let pair_ac = batch_dense.anti_commutation_matrix(&batch_dense);
        assert_eq!(self_ac, pair_ac);

        let zx = batch_dense.zx_upper_couplings();
        for i in 0..batch_size {
            for j in 0..batch_size {
                assert_eq!(
                    self_ac.get((i, j)),
                    anti_commutes_with(&dense_paulis[i], &dense_paulis[j])
                );
                let expected_zx = i < j && dense_paulis[i].z_bits().dot(dense_paulis[j].x_bits());
                assert_eq!(zx.get((i, j)), expected_zx);
            }
        }
    }
}

#[test]
fn dense_pauli_support_boundary_cases() {
    let empty = DensePauli::from_bits(AlignedBitVec::zeros(0), AlignedBitVec::zeros(0), 0);
    assert!(empty.support().next().is_none());

    let all_zero = DensePauli::from_bits(AlignedBitVec::zeros(600), AlignedBitVec::zeros(600), 2);
    assert!(all_zero.support().next().is_none());

    let mut x_only_bits = AlignedBitVec::zeros(600);
    for index in [63, 64, 511, 512] {
        x_only_bits.assign_index(index, true);
    }
    let x_only = DensePauli::from_bits(x_only_bits, AlignedBitVec::zeros(600), 0);
    assert_eq!(x_only.support().collect::<Vec<_>>(), vec![63, 64, 511, 512]);

    let mut z_only_bits = AlignedBitVec::zeros(600);
    for index in [63, 64, 511, 512] {
        z_only_bits.assign_index(index, true);
    }
    let z_only = DensePauli::from_bits(AlignedBitVec::zeros(600), z_only_bits, 1);
    assert_eq!(z_only.support().collect::<Vec<_>>(), vec![63, 64, 511, 512]);

    let mut mixed_x = AlignedBitVec::zeros(600);
    let mut mixed_z = AlignedBitVec::zeros(600);
    for index in [0, 64, 511, 512] {
        mixed_x.assign_index(index, true);
    }
    for index in [63, 64, 512, 599] {
        mixed_z.assign_index(index, true);
    }
    let mixed = DensePauli::from_bits(mixed_x, mixed_z, 3);
    assert_eq!(mixed.support().collect::<Vec<_>>(), vec![0, 63, 64, 511, 512, 599]);
}

#[test]
fn pauli_support_unequal_lengths_and_fallbacks() {
    let mut short_x = AlignedBitVec::zeros(64);
    for index in [0, 63] {
        short_x.assign_index(index, true);
    }
    let mut long_z = AlignedBitVec::zeros(600);
    for index in [63, 64, 512, 599] {
        long_z.assign_index(index, true);
    }
    let x_shorter = DensePauli::from_bits(short_x, long_z.clone(), 0);
    assert_eq!(x_shorter.support().collect::<Vec<_>>(), vec![0, 63, 64, 512, 599]);

    let z_empty = DensePauli::from_bits(long_z, AlignedBitVec::zeros(0), 1);
    assert_eq!(z_empty.support().collect::<Vec<_>>(), vec![63, 64, 512, 599]);

    let mut bitvec_x = BitVec::zeros(70);
    for index in [1, 63, 64] {
        bitvec_x.assign_index(index, true);
    }
    let mut bitvec_z = BitVec::zeros(520);
    for index in [64, 511, 512] {
        bitvec_z.assign_index(index, true);
    }
    let bitvec_pauli = PauliUnitary::from_bits(bitvec_x, bitvec_z, 2u8);
    assert_eq!(bitvec_pauli.support().collect::<Vec<_>>(), vec![1, 63, 64, 511, 512]);

    let sparse_x: IndexSet = [2, 64, 512].into_iter().collect();
    let sparse_z: IndexSet = [63, 64, 513].into_iter().collect();
    let sparse_pauli = SparsePauli::from_bits(sparse_x, sparse_z, 3);
    assert_eq!(sparse_pauli.support().collect::<Vec<_>>(), vec![2, 63, 64, 512, 513]);
}

proptest! {
    #[test]
    fn dense_pauli_support_matches_boolean_union(
        (x_bits, z_bits, phase) in (0usize..=1100).prop_flat_map(|length| {
            (
                prop::collection::vec(any::<bool>(), length),
                prop::collection::vec(any::<bool>(), length),
                0u8..4,
            )
        })
    ) {
        let expected: Vec<usize> = x_bits
            .iter()
            .zip(&z_bits)
            .enumerate()
            .filter_map(|(index, (&x_bit, &z_bit))| (x_bit || z_bit).then_some(index))
            .collect();
        let pauli = DensePauli::from_bits(
            x_bits.into_iter().collect::<AlignedBitVec>(),
            z_bits.into_iter().collect::<AlignedBitVec>(),
            phase,
        );
        prop_assert_eq!(pauli.support().collect::<Vec<_>>(), expected);
    }
}
