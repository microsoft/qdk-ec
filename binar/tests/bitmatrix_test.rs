use binar::matrix::tiny_matrix::{tiny_matrix_from_bitmatrix, tiny_matrix_rref};
use binar::matrix::{
    AlignedBitMatrix, AlignedEchelonForm as EchelonForm, complete_to_full_rank_row_basis, directly_summed,
    kernel_basis_matrix, row_stacked,
};
use binar::vec::AlignedBitVec;
use binar::{BitBlock, BitLength, Bitwise, BitwiseMut, BitwisePairMut, IndexSet};
use proptest::prelude::*;
use rand::{RngExt, SeedableRng};
use sorted_iter::SortedIterator;
use sorted_iter::assume::AssumeSortedByItemExt;
use std::collections::{BTreeMap, HashSet};
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::str::FromStr;

#[test]
fn matrix_hashing_uses_shape_and_contents() {
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    let zero = AlignedBitMatrix::zeros(1, 65);
    let zero_hash = hasher.hash_one(&zero);
    assert_ne!(zero_hash, hasher.hash_one(AlignedBitMatrix::zeros(2, 65)));

    for column in [0, 64] {
        let mut matrix = zero.clone();
        matrix.set((0, column), true);
        assert_ne!(zero_hash, hasher.hash_one(matrix), "column {column}");
    }
}

#[test]
fn matrix_hashing_uses_logical_row_order() {
    for column_count in [0, 1, 63, 64, 65, 511, 512, 513] {
        let mut matrix = AlignedBitMatrix::zeros(2, column_count);
        if column_count != 0 {
            matrix.set((0, column_count - 1), true);
        }
        matrix.swap_rows(0, 1);
        let matrix_ref = &matrix;
        let equal = AlignedBitMatrix::from_iter(
            (0..matrix.row_count()).map(|row| (0..column_count).map(move |column| matrix_ref[(row, column)])),
            column_count,
        );
        assert_eq!(matrix, equal);
        assert!(HashSet::from([matrix]).contains(&equal));
    }
}

proptest! {
    #[test]
    fn shape(row_count in 0..100usize, column_count in 0..100usize) {
        let matrix = AlignedBitMatrix::with_shape(row_count, column_count);
        assert_eq!(matrix.row_count(), row_count);
        assert_eq!(matrix.column_count(), column_count);
        assert_eq!(matrix.shape(), (row_count, column_count));
    }

    #[test]
    fn zeros(row_count in 0..100usize, column_count in 0..100usize) {
        let matrix = AlignedBitMatrix::zeros(row_count, column_count);
        for irow in 0..matrix.row_count() {
            for icol in 0..matrix.column_count() {
                assert!(!matrix[(irow, icol)]);
            }
        }
    }

    // #[test]
    // fn ones(row_count in 0..100usize, column_count in 0..100usize) {
    //     let matrix = AlignedBitMatrix::ones(row_count, column_count);
    //     for index in iproduct!(0..matrix.row_count(), 0..matrix.column_count()) {
    //         assert_eq!(matrix[index], true);
    //     }
    // }

    #[test]
    fn indexing(matrix in arbitrary_bitmatrix(100)) {
        for irow in 0..matrix.row_count() {
            for icol in 0..matrix.column_count() {
                assert_eq!(matrix[(irow, icol)], matrix[[irow, icol]]);
            }
        }
    }

    #[test]
    fn clone(matrix in arbitrary_bitmatrix(100)) {
        assert_eq!(matrix, matrix.clone());
    }

    #[test]
    fn swap_rows(matrix in nonempty_bitmatrix(100), raw_row_indexes in (0..100usize, 0..100usize)) {
        let row_indexes = [raw_row_indexes.0 % matrix.row_count(), raw_row_indexes.1 % matrix.row_count()];
        let mut swapped = matrix.clone();
        swapped.swap_rows(row_indexes[0], row_indexes[1]);
        for column_index in 0..matrix.column_count() {
            assert_eq!(matrix[[row_indexes[0], column_index]], swapped[[row_indexes[1], column_index]]);
        }
        for row_index in (0..matrix.row_count()).collect::<HashSet<usize>>().difference(&HashSet::from(row_indexes)) {
            for column_index in 0..matrix.column_count() {
                assert_eq!(matrix[[*row_index, column_index]], swapped[[*row_index, column_index]]);
            }
        }
    }

    #[test]
    fn swap_columns(matrix in nonempty_bitmatrix(100), raw_column_indexes in (0..100usize, 0..100usize)) {
        let column_indexes = [raw_column_indexes.0 % matrix.column_count(), raw_column_indexes.1 % matrix.column_count()];
        let mut swapped = matrix.clone();
        swapped.swap_columns(column_indexes[0], column_indexes[1]);
        for row_index in 0..matrix.row_count() {
            assert_eq!(matrix[[row_index, column_indexes[0]]], swapped[[row_index, column_indexes[1]]]);
        }
        for column_index in (0..matrix.column_count()).collect::<HashSet<usize>>().difference(&HashSet::from(column_indexes)) {
            for row_index in 0..matrix.row_count() {
                assert_eq!(matrix[[row_index, *column_index]], swapped[[row_index, *column_index]]);
            }
        }
    }

    #[test]
    fn addition((left, right) in equal_shape_bitmatrices(100)) {
        let sum = &left + &right;
        for irow in 0..left.row_count() {
            for icol in 0..right.column_count() {
                let index = (irow, icol);
                assert_eq!(sum[index], left[index] ^ right[index]);
            }
        }
        assert_eq!(sum, &right + &left);
    }

    #[test]
    fn addition_inplace((mut left, right) in equal_shape_bitmatrices(100)) {
        let sum = &left + &right;
        left += &right;
        assert_eq!(sum, left);
    }

    #[test]
    fn xor((left, right) in equal_shape_bitmatrices(100)) {
        assert_eq!(&left ^ &right, &left + &right);
    }

    #[test]
    fn xor_inplace((mut left, right) in equal_shape_bitmatrices(100)) {
        let xor = &left ^ &right;
        left ^= &right;
        assert_eq!(xor, left);
    }

    #[test]
    fn and((left, right) in equal_shape_bitmatrices(100)) {
        let and = &left & &right;
        for irow in 0..left.row_count() {
            for icol in 0..left.column_count() {
                let index = (irow, icol);
                assert_eq!(and[index], left[index] & right[index]);
            }
        }
        assert_eq!(and, &right & &left);
    }


    #[test]
    fn and_inplace((mut left, right) in equal_shape_bitmatrices(100)) {
        let and = &left & &right;
        left &= &right;
        assert_eq!(and, left);
    }

    #[test]
    fn equality(left in arbitrary_bitmatrix(100), right in arbitrary_bitmatrix(100)) {
        let mut are_equal = left.shape() == right.shape();
        if are_equal {
            for irow in 0..left.row_count() {
                for icol in 0..right.column_count() {
                    let index = (irow, icol);
                    are_equal &= left[index] == right[index];
                }
            }
        }
        assert_eq!(left == right, are_equal);
    }

    #[test]
    fn transpose(matrix in arbitrary_bitmatrix(100)) {
        let transposed = matrix.transposed();
        for row in 0..matrix.row_count() {
            for column in 0..matrix.column_count() {
                assert_eq!(matrix[(row, column)], transposed[(column, row)]);
            }
        }
    }

    #[test]
    fn inverse(matrix in invertible_bitmatrix(100)) {
        let inverted = matrix.inverted();
        let identity = AlignedBitMatrix::identity(matrix.row_count());
        assert_eq!(&matrix * &inverted, identity);
    }

    #[test]
    fn complete_to_full_rank((matrix, row_count) in invertible_with_row_count(100)) {
        let row_indices: Vec<usize> = (0..row_count).collect();
        let col_indices: Vec<usize> = (0..matrix.column_count()).collect();
        let submatrix = matrix.submatrix(&row_indices, &col_indices);
        let completed = complete_to_full_rank_row_basis(&submatrix).expect("submatrix of invertible should have full row rank");
        assert_eq!(completed.row_count(), completed.column_count());
        let mut check = completed.clone();
        let rank = check.echelonize().len();
        assert_eq!(rank, completed.column_count(), "completed matrix should have full rank");
        for row_index in 0..row_count {
            assert_eq!(completed.row(row_index).into_iter().collect::<Vec<_>>(), submatrix.row(row_index).into_iter().collect::<Vec<_>>(), "first rows should be preserved");
        }
    }

    #[test]
    fn echelon_form(matrix in arbitrary_bitmatrix(100)) {
        let mut echeloned = matrix.clone();
        let profile = echeloned.echelonize();
        assert!(is_rref(&echeloned, &profile));
        assert!(preserves_rowspan_of(&matrix, &echeloned));
    }

    #[test]
    fn tiny_matrix_echelon_form(aligned_matrix in fixed_size_bitmatrix(32,60)) {
        use binar::BitMatrix;
        let matrix = BitMatrix::from_aligned(aligned_matrix);
        let mut echeloned = matrix.clone();
        let _ = echeloned.echelonize();
        let mut tiny1 = tiny_matrix_from_bitmatrix::<32>(&matrix);
        tiny_matrix_rref::<32,60>(&mut tiny1);
        let tiny2 = tiny_matrix_from_bitmatrix::<32>(&echeloned);
        assert_eq!(tiny1,tiny2);
    }

    #[test]
    fn direct_sum(left in arbitrary_bitmatrix(100), right in arbitrary_bitmatrix(100)) {
        let summed = directly_summed([&left, &right]);
        let expected_shape = (left.row_count() + right.row_count(), left.column_count() + right.column_count());
        assert_eq!(expected_shape, summed.shape());
        for row_index in 0..left.row_count() {
            for column_index in 0..left.column_count() {
                assert_eq!(left[(row_index, column_index)], summed[(row_index, column_index)]);
            }
            for column_index in left.column_count()..summed.column_count() {
                assert!(!summed[(row_index, column_index)]);
            }
        }
        for row_index in 0..right.row_count() {
            for column_index in 0..right.column_count() {
                assert_eq!(right[(row_index, column_index)], summed[(left.row_count() + row_index, left.column_count() + column_index)]);
            }
            for column_index in 0..left.column_count() {
                assert!(!summed[(left.row_count() + row_index, column_index)]);
            }
        }
    }

    #[test]
    fn sparse_columns_roundtrip(matrix in arbitrary_bitmatrix(50)) {
        let columns = matrix.sparse_columns();
        let reconstructed = AlignedBitMatrix::from_sparse_columns(&columns, matrix.row_count(), matrix.column_count()).unwrap();
        assert_eq!(matrix, reconstructed);
    }

    #[test]
    fn sparse_rows_roundtrip(matrix in arbitrary_bitmatrix(50)) {
        let rows = matrix.sparse_rows();
        let reconstructed = AlignedBitMatrix::from_sparse_rows(&rows, matrix.row_count(), matrix.column_count()).unwrap();
        assert_eq!(matrix, reconstructed);
    }

}

macro_rules! bitmatrix{
    ($($t:tt)+) => {
        AlignedBitMatrix::from_str(stringify!($($t)+)).unwrap()
    };
}

prop_compose! {
   fn arbitrary_bitmatrix(max_dimension: usize)(
       shape in (0..=max_dimension, 0..=max_dimension),
       seed in any::<u64>()
   ) -> AlignedBitMatrix {
       seeded_bitmatrix(shape.0, shape.1, seed)
   }
}

prop_compose! {
   fn fixed_size_bitmatrix(row_count: usize, column_count: usize)(seed in any::<u64>()) -> AlignedBitMatrix {
       seeded_bitmatrix(row_count, column_count, seed)
   }
}

prop_compose! {
   fn invertible_bitmatrix(max_dimension: usize)(dimension in 1..=max_dimension, seed in any::<u64>()) -> AlignedBitMatrix {
       seeded_invertible_bitmatrix(dimension, seed)
   }
}

prop_compose! {
   fn nonempty_bitmatrix(max_dimension: usize)(
       shape in (1..=max_dimension, 1..=max_dimension),
       seed in any::<u64>()
   ) -> AlignedBitMatrix {
       seeded_bitmatrix(shape.0, shape.1, seed)
   }
}

prop_compose! {
   fn equal_shape_bitmatrices(max_dimension: usize)(
       shape in (1..=max_dimension, 1..=max_dimension),
       seeds in (any::<u64>(), any::<u64>())
   ) -> (AlignedBitMatrix, AlignedBitMatrix) {
       (seeded_bitmatrix(shape.0, shape.1, seeds.0), seeded_bitmatrix(shape.0, shape.1, seeds.1))
   }
}

prop_compose! {
   fn invertible_with_row_count(max_dimension: usize)(dimension in 0..=max_dimension, seed in any::<u64>())(row_count in 0..=dimension, matrix in Just(seeded_invertible_bitmatrix(dimension, seed))) -> (AlignedBitMatrix, usize) {
       (matrix, row_count)
   }
}

// #[test]
// fn reduce() {
//     for _ in 0..100 {
//         let array = random_bitmatrix(100, 100);
//         let reduced = rref(array);
//         assert!(is_rref(&reduced));
//     }

//     for _ in 0..100 {
//         let array = random_bitmatrix(50, 100);
//         let (reduced, profile) = rref_with_rank_profile(array);
//         assert_eq!(profile.len(), reduced.row_count());
//         assert!(is_rref(&reduced));
//     }

//     {
//         let matrix = bitmatrix!(
//             |10 011 01|
//             |.. 111 01|
//             |.. ... 10|);
//         assert!(is_rref(&matrix));
//         let (reduced, profile) = rref_with_rank_profile(matrix);
//         assert!(is_rref(&reduced));
//         assert_eq!(profile, vec![0, 2, 5]);
//     }
// }

#[test]
fn matrix_row_is_unit_rejects_extra_bits_in_other_blocks() {
    let first_bit_index = 0;
    let second_block_bit_index = BitBlock::BLOCK_BIT_LEN;
    let width = second_block_bit_index + 1;
    let mut matrix = AlignedBitMatrix::zeros(1, width);
    matrix.set((0, first_bit_index), true);
    matrix.set((0, second_block_bit_index), true);

    let row = matrix.row(0);
    assert_eq!(row.weight(), 2);
    assert!(!row.is_unit(first_bit_index));
    assert!(!row.is_unit(second_block_bit_index));
}

#[test]
fn test_echelon_form() {
    for _ in 0..100 {
        check_echelon_form_on_random_matrix(100, 100);
    }
    for _ in 0..100 {
        check_echelon_form_on_random_matrix(50, 100);
    }
}

fn check_echelon_form_on_random_matrix(nrows: usize, ncols: usize) {
    let array = random_bitmatrix(nrows, ncols);
    let echelon_form = EchelonForm::new(array.clone());
    assert!(is_rref(&echelon_form.matrix, &echelon_form.pivots));
    assert_eq!(&echelon_form.transform * &array, echelon_form.matrix);
    assert_eq!(
        &echelon_form.transform * &echelon_form.transform_inv_t.transposed(),
        AlignedBitMatrix::identity(array.row_count())
    );
}

#[test]
fn test_mul() {
    println!("0");
    let x = bitmatrix!(
        |01|
        |10|);
    let id = bitmatrix!(
        |10|
        |01|);
    println!("1");
    assert_eq!(&x * &x, id);
    assert_eq!(&x * &id, x);
    assert_eq!(&id * &x, x);

    // multiplication is associative
    println!("2");
    for _ in 0..100 {
        let a = random_bitmatrix(10, 10);
        let b = random_bitmatrix(10, 10);
        let c = random_bitmatrix(10, 10);
        assert_eq!(&(&a * &b) * &c, &a * &(&b * &c));
    }

    println!("3");
    // multiplication by zero is zero
    for _ in 0..100 {
        let a = random_bitmatrix(10, 10);
        let z = AlignedBitMatrix::zeros(10, 10);
        assert_eq!(&a * &z, z);
    }

    // multiplication by id
    for _ in 0..100 {
        let a = random_bitmatrix(3, 3);
        let id = AlignedBitMatrix::identity(3);
        assert_eq!(&a * &id, a);
    }
}

#[test]
fn test_mul_large_matrices() {
    // Test multiplication at sizes where M4RI optimizations matter
    for size in [100, 500, 1000] {
        let a = random_bitmatrix(size, size);
        let id = AlignedBitMatrix::identity(size);

        // A * I = A
        assert_eq!(&a * &id, a, "A * I != A for size {size}");

        // I * A = A
        assert_eq!(&id * &a, a, "I * A != A for size {size}");

        // A * 0 = 0
        let zero = AlignedBitMatrix::zeros(size, size);
        assert_eq!(&a * &zero, zero, "A * 0 != 0 for size {size}");
    }
}

#[test]
fn test_mul_transpose_large_matrices() {
    // Test mul_transpose at various sizes
    for size in [100, 500, 1000] {
        let a = random_bitmatrix(size, size);
        let b = random_bitmatrix(size, size);

        // A * B^T via mul_transpose should equal A * B.transposed()
        let result_transpose = a.mul_transpose(&b);
        let result_manual = &a * &b.transposed();
        assert_eq!(
            result_transpose, result_manual,
            "mul_transpose_m4ri != mul(transposed) for size {size}"
        );
    }
}

#[test]
fn test_mul_non_square_matrices() {
    // Test non-square matrix multiplication
    let sizes = [(100, 200, 150), (200, 100, 300), (500, 1000, 500)];

    for (rows_a, cols_a_rows_b, cols_b) in sizes {
        let a = random_bitmatrix(rows_a, cols_a_rows_b);
        let b = random_bitmatrix(cols_a_rows_b, cols_b);

        let result = &a * &b;
        assert_eq!(
            result.shape(),
            (rows_a, cols_b),
            "Wrong result shape for ({rows_a}x{cols_a_rows_b}) * ({cols_a_rows_b}x{cols_b})"
        );

        // Verify with identity: A * I = A
        let id = AlignedBitMatrix::identity(cols_a_rows_b);
        assert_eq!(&a * &id, a);
    }
}

#[test]
fn test_mul_associativity_large() {
    // Test associativity at larger sizes
    for size in [100, 300] {
        let a = random_bitmatrix(size, size);
        let b = random_bitmatrix(size, size);
        let c = random_bitmatrix(size, size);

        let left = &(&a * &b) * &c;
        let right = &a * &(&b * &c);
        assert_eq!(left, right, "(A*B)*C != A*(B*C) for size {size}");
    }
}

proptest::proptest! {
    #[test]
    fn test_echelon_form_solve(matrix in nonempty_bitmatrix(5)) {
        test_solve_of(&matrix);
    }

    #[test]
    fn test_echelon_form_transpose_solve(matrix in nonempty_bitmatrix(5)) {
        test_transpose_solve_of(&matrix);
    }
}

#[test]
fn test_kernel_basis() {
    let num_cols = 100;
    for _ in 0..100 {
        let mut matrix = random_bitmatrix(50, 100);
        let rrp = matrix.echelonize();
        let mut kernel_basis_matrix = kernel_basis_matrix(&matrix);
        let prod = &matrix * &kernel_basis_matrix.transposed();
        assert!(prod.is_zero());
        let rrpc = kernel_basis_matrix.echelonize();
        assert_eq!(rrp.len() + rrpc.len(), num_cols);
    }
}

fn preserves_rowspan_of(matrix: &AlignedBitMatrix, rref_matrix: &AlignedBitMatrix) -> bool {
    let profile = fast_profile_of(rref_matrix);
    let mut profile_rows = BTreeMap::new();
    for (row_index, column_index) in profile.iter().enumerate() {
        profile_rows.insert(column_index, row_index);
    }
    for row in matrix.rows() {
        let mut reduced = AlignedBitVec::from_view(&row);
        let support = row
            .support()
            .assume_sorted_by_item()
            .intersection(profile.iter().copied().assume_sorted_by_item());

        for column_index in support {
            let row_index = profile_rows[&column_index];
            let rref_row = AlignedBitVec::from_view(&rref_matrix.row(row_index));
            reduced.bitxor_assign(&rref_row);
        }
        if reduced.weight() > 0 {
            return false;
        }
    }
    true
}

fn is_rref(matrix: &AlignedBitMatrix, with_profile: &[usize]) -> bool {
    let expected_profile = fast_profile_of(matrix);
    (expected_profile == with_profile) && columns_are_pivots_of(matrix, with_profile)
}

fn columns_are_pivots_of(matrix: &AlignedBitMatrix, column_indexes: &[usize]) -> bool {
    for &column_index in column_indexes {
        let column = matrix.column(column_index);
        if column.weight() != 1 {
            return false;
        }
    }
    true
}

fn fast_profile_of(matrix: &AlignedBitMatrix) -> Vec<usize> {
    let mut profile = vec![];
    for row_index in 0..matrix.row_count() {
        let row = matrix.row(row_index);
        let pivot = row.into_iter().position(|bit| bit);
        if pivot.is_none() {
            break;
        }
        profile.push(pivot.unwrap());
    }
    profile
}

fn seeded_bitmatrix(row_count: usize, column_count: usize, seed: u64) -> AlignedBitMatrix {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut matrix = AlignedBitMatrix::with_shape(row_count, column_count);
    for row_index in 0..row_count {
        for column_index in 0..column_count {
            matrix.set((row_index, column_index), rng.random::<bool>());
        }
    }
    for _ in 0..row_count {
        let from_index = rng.random_range(0..row_count);
        let to_index = rng.random_range(0..row_count);
        matrix.swap_rows(from_index, to_index);
    }
    matrix
}

fn random_bitmatrix(row_count: usize, column_count: usize) -> AlignedBitMatrix {
    seeded_bitmatrix(row_count, column_count, rand::rng().random())
}

fn seeded_invertible_bitmatrix(dimension: usize, seed: u64) -> AlignedBitMatrix {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    AlignedBitMatrix::random_invertible(dimension, &mut rng)
}

#[test]
fn test_echelon_form_solve_examples() {
    let mut matrix = AlignedBitMatrix::zeros(2, 4);
    matrix.set((0, 2), true);
    matrix.set((0, 3), true);
    matrix.set((1, 0), true);
    matrix.set((1, 1), true);
    matrix.set((1, 2), true);
    matrix.set((1, 3), true);
    test_solve_of(&matrix);
}

#[test]
fn test_echelon_form_examples() {
    let mut matrix = AlignedBitMatrix::zeros(2, 4);
    matrix.set((0, 2), true);
    matrix.set((0, 3), true);
    matrix.set((1, 0), true);
    matrix.set((1, 1), true);
    matrix.set((1, 2), true);
    matrix.set((1, 3), true);
    let echelon_form = EchelonForm::new(matrix.clone());
    assert_eq!(matrix, &echelon_form.transform_inv_t * &echelon_form.matrix);
    assert_eq!(&echelon_form.transform * &matrix, echelon_form.matrix);
}

fn test_solve_of(matrix: &AlignedBitMatrix) {
    let echelon_form = EchelonForm::new(matrix.clone());
    let all_combinations = column_combinations_of(matrix);
    let target_count = 1 << matrix.row_count();

    for target_index in 0..target_count {
        let target = bitvec_from_usize(target_index, matrix.row_count());
        let solution = echelon_form.solve(&target.as_view());
        if all_combinations.contains(&target) {
            let solution_bitvec = solution.expect("Expected a solution but got None");
            let result = matrix * &solution_bitvec.as_view();
            assert_eq!(result, target);
        } else {
            assert!(solution.is_none());
        }
    }
}

fn test_transpose_solve_of(matrix: &AlignedBitMatrix) {
    let echelon_form = EchelonForm::new(matrix.clone());
    let transpose = matrix.transposed();
    let all_combinations = column_combinations_of(&transpose);
    let target_count = 1 << transpose.row_count();

    for target_index in 0..target_count {
        let target = bitvec_from_usize(target_index, transpose.row_count());
        let solution = echelon_form.transpose_solve(&target.as_view());
        if all_combinations.contains(&target) {
            let solution_bitvec = solution.expect("Expected a solution but got None");
            let result = &transpose * &solution_bitvec.as_view();
            assert_eq!(
                result, target,
                "Failed to verify solution for target {:?}, result: {:?}, solution: {:?}, matrix: \n{} \n rref: \n{}",
                target, result, solution_bitvec, matrix, echelon_form.matrix
            );
        } else {
            assert!(solution.is_none());
        }
    }
}

fn bitvec_from_usize(value: usize, size: usize) -> AlignedBitVec {
    let mut bitvec = AlignedBitVec::zeros(size);
    for bit in 0..size {
        if (value >> bit) & 1 == 1 {
            bitvec.assign_index(bit, true);
        }
    }
    bitvec
}

fn column_combinations_of(matrix: &AlignedBitMatrix) -> std::collections::HashSet<AlignedBitVec> {
    let mut all_combinations = std::collections::HashSet::new();
    let num_combinations = 1 << matrix.column_count(); // 2^column_count

    for combination in 0..num_combinations {
        let mut result = AlignedBitVec::zeros(matrix.row_count());

        // For each bit in the combination, add the corresponding column to the result
        for col in 0..matrix.column_count() {
            if (combination >> col) & 1 == 1 {
                // Add column `col` to the result using XOR (since we're in GF(2))
                for row in 0..matrix.row_count() {
                    if matrix.get((row, col)) {
                        result.assign_index(row, !result.index(row));
                    }
                }
            }
        }

        all_combinations.insert(result);
    }

    all_combinations
}

#[test]
fn transpose_kernel_test() {
    let mut random_data: [u64; 64] = [0; 64];
    let mut rng = rand::rng();
    for value in &mut random_data {
        *value = rng.random();
    }

    let mut transpose_data = random_data;
    binar::matrix::transpose_kernel::transpose_64x64_inplace(&mut transpose_data);
    for (i, &row) in random_data.iter().enumerate() {
        for (j, &column) in transpose_data.iter().enumerate() {
            let original_bit = (row >> j) & 1;
            let transposed_bit = (column >> i) & 1;
            assert_eq!(original_bit, transposed_bit, "Mismatch at ({i}, {j})");
        }
    }
}

#[test]
fn test_echelon_form_solve_wide_matrix() {
    let matrix = random_bitmatrix(5, 600);
    let echelon_form = EchelonForm::new(matrix.clone());
    for _ in 0..100 {
        let target = random_bitvec(5);
        if let Some(solution) = echelon_form.solve(&target.as_view()) {
            let result = &matrix * &solution.as_view();
            assert_eq!(result, target);
        }
    }
}

#[test]
fn test_echelon_form_solve_tall_matrix() {
    let matrix = random_bitmatrix(600, 5);
    println!("matrix capacity: {:?}", matrix.capacity());
    let echelon_form = EchelonForm::new(matrix.clone());
    for _ in 0..100 {
        let target = random_bitvec(600);
        if let Some(solution) = echelon_form.solve(&target.as_view()) {
            let result = &matrix * &solution.as_view();
            assert_eq!(result, target);
        }
    }
}

#[test]
fn test_echelon_form_transpose_solve_wide_matrix() {
    let matrix = random_bitmatrix(5, 600);
    let echelon_form = EchelonForm::new(matrix.clone());
    let transpose = matrix.transposed();
    for _ in 0..100 {
        let target = random_bitvec(600);
        if let Some(solution) = echelon_form.transpose_solve(&target.as_view()) {
            let result = &transpose * &solution.as_view();
            assert_eq!(result, target);
        }
    }
}

#[test]
fn test_echelon_form_transpose_solve_tall_matrix() {
    let matrix = random_bitmatrix(600, 5);
    let echelon_form = EchelonForm::new(matrix.clone());
    let transpose = matrix.transposed();
    for _ in 0..100 {
        let target = random_bitvec(5);
        if let Some(solution) = echelon_form.transpose_solve(&target.as_view()) {
            let result = &transpose * &solution.as_view();
            assert_eq!(result, target);
        }
    }
}

#[test]
#[should_panic(expected = "assertion")]
fn test_echelon_form_solve_panics_on_wrong_target_length() {
    use binar::{BitMatrix, BitVec, EchelonForm};

    let matrix = BitMatrix::from_aligned(random_bitmatrix(5, 600));
    let echelon = EchelonForm::new(matrix);
    let wrong_target = BitVec::zeros(600);
    let _ = echelon.solve(&wrong_target.as_view());
}

#[test]
#[should_panic(expected = "assertion")]
fn test_echelon_form_transpose_solve_panics_on_wrong_target_length() {
    use binar::{BitMatrix, BitVec, EchelonForm};

    let matrix = BitMatrix::from_aligned(random_bitmatrix(5, 600));
    let echelon = EchelonForm::new(matrix);
    let wrong_target = BitVec::zeros(5);
    let _ = echelon.transpose_solve(&wrong_target.as_view());
}

fn random_bitvec(size: usize) -> AlignedBitVec {
    let mut bitvec = AlignedBitVec::zeros(size);
    for index in 0..size {
        bitvec.assign_index(index, rand::rng().random());
    }
    bitvec
}

#[test]
fn test_dot_mul_transpose_and_congruence_across_size_thresholds() {
    for &n in &[4usize, 17, 63, 64, 65, 143, 144, 150] {
        let a = random_bitmatrix(n, n);
        let b = random_bitmatrix(n, n);
        assert_eq!(a.mul_transpose(&b), a.dot(&b.transposed()));
        assert_eq!(a.congruence(&b), b.dot(&a).dot(&b.transposed()));
    }
}

#[test]
fn bitmatrix_constructors_clear_excess_tail_bits() {
    use binar::vec::BIT_BLOCK_WORD_COUNT;
    use binar::{BitBlock, BitMatrix, Bitwise};

    let mut dirty_aligned = AlignedBitMatrix::zeros(1, 5);
    dirty_aligned.row_mut(0).assign_index(10, true);
    dirty_aligned.row_mut(0).assign_index(511, true);

    for (mut matrix, expected_weight) in [
        (BitMatrix::from_aligned(dirty_aligned.clone()), 0),
        (BitMatrix::from(dirty_aligned), 0),
        (BitMatrix::from_words(&[u64::MAX; BIT_BLOCK_WORD_COUNT], 5), 5),
        (BitMatrix::from_bytes(&[0xFF; std::mem::size_of::<BitBlock>()], 5), 5),
    ] {
        assert_eq!(matrix.row(0).weight(), expected_weight);
        assert_eq!(matrix.rows().next().unwrap().weight(), expected_weight);
        assert_eq!(matrix.row_mut(0).weight(), expected_weight);
    }

    assert!(BitMatrix::from_words(&[!0b11111u64, u64::MAX, 0, 0, 0, 0, 0, u64::MAX], 5).is_zero());
}

#[test]
fn dot_and_mul_transpose_ignore_padding_bits() {
    for columns in [1usize, 63, 64, 65] {
        let row = AlignedBitVec::ones(columns);
        let from_rows = AlignedBitMatrix::from_row_iter([row.as_view()].into_iter(), columns);
        let mut dirty = AlignedBitMatrix::zeros(1, columns);
        dirty.row_mut(0).assign(&row);
        let identity = AlignedBitMatrix::identity(columns);
        let expected_ones = AlignedBitMatrix::ones(1, columns);
        let mut expected_parity = AlignedBitMatrix::zeros(1, 1);
        expected_parity.set((0, 0), columns % 2 == 1);

        assert_eq!(from_rows.dot(&identity), expected_ones);
        assert_eq!(from_rows.mul_transpose(&from_rows), expected_parity);
        assert_eq!(dirty.dot(&identity), expected_ones);
        assert_eq!(dirty.mul_transpose(&dirty), expected_parity);
    }
}

#[test]
fn row_stacked_respects_swap_rows() {
    let mut m = AlignedBitMatrix::identity(4);
    m.swap_rows(0, 3);
    assert!(m.get((0, 3)));
    assert!(!m.get((0, 0)));

    let stacked = row_stacked([&m]);
    assert!(stacked.get((0, 3)), "row_stacked did not preserve swap_rows");
    assert!(!stacked.get((0, 0)), "row_stacked did not preserve swap_rows");
    assert!(stacked.get((3, 0)));
    assert!(!stacked.get((3, 3)));
    assert_eq!(m, stacked);
}

#[test]
fn row_stacked_respects_permute_rows() {
    let mut m = AlignedBitMatrix::identity(3);
    m.permute_rows(&[2, 0, 1]);

    let stacked = row_stacked([&m]);
    for r in 0..3 {
        for c in 0..3 {
            assert_eq!(stacked.get((r, c)), m.get((r, c)), "mismatch at ({r}, {c})");
        }
    }
}

#[test]
fn directly_summed_preserves_unaligned_and_empty_blocks() {
    let a = AlignedBitMatrix::ones(3, 5);
    let empty_cols = AlignedBitMatrix::zeros(2, 0);
    let b = AlignedBitMatrix::identity(67);
    let sum = directly_summed([&a, &empty_cols, &b]);
    assert_eq!(sum.shape(), (72, 72));
    for row in 0..72 {
        for col in 0..72 {
            let expected = (row < 3 && col < 5) || (row >= 5 && col >= 5 && row == col);
            assert_eq!(sum.get((row, col)), expected, "mismatch at ({row}, {col})");
        }
    }
}

#[test]
fn submatrix_handles_contiguous_unaligned_and_swapped_rows() {
    let mut matrix = random_bitmatrix(10, 140);
    matrix.swap_rows(1, 8);
    let rows = [8, 0, 1, 5];
    let contig_cols: Vec<usize> = (37..135).collect();
    let sub = matrix.submatrix(&rows, &contig_cols);
    for (ri, &r) in rows.iter().enumerate() {
        for (ci, &c) in contig_cols.iter().enumerate() {
            assert_eq!(sub.get((ri, ci)), matrix.get((r, c)), "contiguous ({ri}, {ci})");
        }
    }
    let arbitrary_cols = [139, 0, 0, 64, 63];
    let sub_arbitrary = matrix.submatrix(&rows, &arbitrary_cols);
    for (ri, &r) in rows.iter().enumerate() {
        for (ci, &c) in arbitrary_cols.iter().enumerate() {
            assert_eq!(
                sub_arbitrary.get((ri, ci)),
                matrix.get((r, c)),
                "arbitrary ({ri}, {ci})"
            );
        }
    }
    assert_eq!(matrix.submatrix(&[], &contig_cols).shape(), (0, contig_cols.len()));
    assert_eq!(matrix.submatrix(&rows, &[]).shape(), (rows.len(), 0));
}

#[test]
fn swap_columns_same_word_cross_word_and_empty() {
    let mut matrix = random_bitmatrix(6, 130);
    let original = matrix.clone();
    matrix.swap_columns(3, 60);
    matrix.swap_columns(17, 129);
    matrix.swap_columns(5, 5);
    for row in 0..6 {
        for col in 0..130 {
            let expected_col = match col {
                3 => 60,
                60 => 3,
                17 => 129,
                129 => 17,
                other => other,
            };
            assert_eq!(
                matrix.get((row, col)),
                original.get((row, expected_col)),
                "mismatch at ({row}, {col})"
            );
        }
    }
    let mut empty = AlignedBitMatrix::zeros(0, 10);
    empty.swap_columns(0, 9);
}

#[test]
#[should_panic(expected = "assertion")]
fn swap_columns_panics_on_out_of_bounds_self_swap() {
    let mut matrix = AlignedBitMatrix::zeros(2, 4);
    matrix.swap_columns(10, 10);
}

#[test]
fn aligned_bitmatrix_from_iter_handles_short_and_long_rows() {
    let mut trailing_consumed = 0usize;
    let long_row = (0..135).inspect(|_| trailing_consumed += 1).map(|i| i % 3 == 0);
    let short_row = [true, false, true].into_iter();
    let matrix = AlignedBitMatrix::from_iter(
        [
            Box::new(long_row) as Box<dyn Iterator<Item = bool>>,
            Box::new(short_row),
        ],
        130,
    );
    assert_eq!(trailing_consumed, 135);
    assert_eq!(matrix.shape(), (2, 130));
    for col in 0..130 {
        assert_eq!(matrix.get((0, col)), col % 3 == 0);
        assert_eq!(matrix.get((1, col)), col == 0 || col == 2);
    }
    assert_eq!(
        AlignedBitMatrix::from_iter(std::iter::empty::<[bool; 0]>(), 64).shape(),
        (0, 64)
    );
    assert_eq!(AlignedBitMatrix::from_iter([[true, false]], 0).shape(), (1, 0));

    let flat = std::cell::RefCell::new([Some(true), None, Some(true), Some(true), None].into_iter());
    let non_fused_rows = (0..2).map(|_| std::iter::from_fn(|| flat.borrow_mut().next().flatten()));
    let non_fused_matrix = AlignedBitMatrix::from_iter(non_fused_rows, 4);
    assert_eq!(non_fused_matrix.shape(), (2, 4));
    assert_eq!(
        (0..4).map(|col| non_fused_matrix.get((0, col))).collect::<Vec<_>>(),
        vec![true, false, false, false]
    );
    assert_eq!(
        (0..4).map(|col| non_fused_matrix.get((1, col))).collect::<Vec<_>>(),
        vec![true, true, false, false]
    );
}

mod bitmatrix_echelon_form_accessors {
    use binar::{BitMatrix, EchelonForm};
    use proptest::prelude::*;

    prop_compose! {
        fn arbitrary_bitmatrix(max_dimension: usize)(
            shape in (0..=max_dimension, 0..=max_dimension),
            seed in any::<u64>()
        ) -> BitMatrix {
            super::seeded_bitmatrix(shape.0, shape.1, seed).into()
        }
    }

    proptest! {
        #[test]
        fn echelon_form_accessors(matrix in arbitrary_bitmatrix(100)) {
            let echelon = EchelonForm::new(matrix.clone());
            let rref = echelon.matrix();
            let transform = echelon.transform();
            assert_eq!(transform.dot(&matrix), rref);
        }

        #[test]
        fn pivots_match_echelonize(matrix in arbitrary_bitmatrix(100)) {
            let mut cloned = matrix.clone();
            let expected_pivots = cloned.echelonize();
            let echelon = EchelonForm::new(matrix);
            assert_eq!(echelon.pivots(), &expected_pivots[..]);
        }
    }

    #[test]
    fn zero_matrix_has_empty_pivots() {
        let m = BitMatrix::zeros(5, 5);
        let echelon = EchelonForm::new(m.clone());
        assert_eq!(echelon.pivots(), [] as [usize; 0]);
        assert_eq!(echelon.transform().dot(&m), echelon.matrix());
    }

    #[test]
    fn identity_matrix_has_sequential_pivots() {
        let n = 6;
        let m = BitMatrix::identity(n);
        let echelon = EchelonForm::new(m.clone());
        let expected: Vec<usize> = (0..n).collect();
        assert_eq!(echelon.pivots(), &expected[..]);
        assert_eq!(echelon.matrix(), m);
        assert_eq!(echelon.transform().dot(&m), echelon.matrix());
    }
}

#[test]
fn row_space_intersection_with_identity() {
    use binar::BitMatrix;
    let id = BitMatrix::identity(5);
    let result = id.row_space_intersection_with(&id);
    assert_eq!(result.rank(), 5);
}

#[test]
fn row_space_intersection_with_with_zero() {
    use binar::BitMatrix;
    let m = BitMatrix::identity(5);
    let zero = BitMatrix::zeros(0, 5);
    let result = m.row_space_intersection_with(&zero);
    assert_eq!(result.rank(), 0);
}

proptest! {
    #[test]
    fn row_space_intersection_with_idempotent(matrix in arbitrary_bitmatrix(30)) {
        let result = matrix.row_space_intersection_with(&matrix);
        assert_eq!(result.rank(), matrix.rank());
    }

    #[test]
    fn row_space_intersection_with_commutative(
        left in arbitrary_bitmatrix(20),
    ) {
        let right_rows = left.row_count().min(10);
        if right_rows == 0 || left.column_count() == 0 {
            return Ok(());
        }
        let right = left.submatrix(
            &(0..right_rows).collect::<Vec<_>>(),
            &(0..left.column_count()).collect::<Vec<_>>()
        );
        let lr = left.row_space_intersection_with(&right);
        let rl = right.row_space_intersection_with(&left);
        prop_assert_eq!(lr.rank(), rl.rank());
    }
}

#[test]
fn sparse_conversion_empty() {
    let m = AlignedBitMatrix::zeros(0, 0);
    assert_eq!(m.sparse_columns().len(), 0);
    assert_eq!(m.sparse_rows().len(), 0);
    let m2 = AlignedBitMatrix::from_sparse_columns(&[], 0, 0).unwrap();
    assert_eq!(m2, m);
}

#[test]
fn sparse_conversion_identity() {
    let m = AlignedBitMatrix::identity(5);
    let cols = m.sparse_columns();
    assert_eq!(cols.len(), 5);
    for (i, col) in cols.iter().enumerate() {
        assert_eq!(col.weight(), 1);
        assert!(col.index(i));
    }
}

#[test]
fn from_sparse_columns_with_trailing_zero_columns() {
    let columns: Vec<IndexSet> = vec![[0, 1].into_iter().collect()];
    let m = AlignedBitMatrix::from_sparse_columns(&columns, 3, 4).unwrap();
    assert_eq!(m.row_count(), 3);
    assert_eq!(m.column_count(), 4);
    assert!(m.get((0, 0)));
    assert!(m.get((1, 0)));
    assert!(!m.get((2, 0)));
    for col in 1..4 {
        for row in 0..3 {
            assert!(!m.get((row, col)));
        }
    }
}

#[test]
fn from_sparse_rows_with_trailing_zero_rows() {
    let rows: Vec<IndexSet> = vec![[0, 2].into_iter().collect()];
    let m = AlignedBitMatrix::from_sparse_rows(&rows, 4, 3).unwrap();
    assert_eq!(m.row_count(), 4);
    assert_eq!(m.column_count(), 3);
    assert!(m.get((0, 0)));
    assert!(m.get((0, 2)));
    for row in 1..4 {
        for col in 0..3 {
            assert!(!m.get((row, col)));
        }
    }
}

#[test]
fn from_sparse_columns_too_many_columns() {
    let columns: Vec<IndexSet> = vec![IndexSet::default(); 3];
    assert!(AlignedBitMatrix::from_sparse_columns(&columns, 2, 2).is_err());
}

#[test]
fn from_sparse_rows_too_many_rows() {
    let rows: Vec<IndexSet> = vec![IndexSet::default(); 3];
    assert!(AlignedBitMatrix::from_sparse_rows(&rows, 2, 2).is_err());
}

#[test]
fn from_sparse_columns_index_out_of_bounds() {
    let columns: Vec<IndexSet> = vec![[5].into_iter().collect()];
    assert!(AlignedBitMatrix::from_sparse_columns(&columns, 3, 1).is_err());
}

#[test]
fn from_sparse_rows_index_out_of_bounds() {
    let rows: Vec<IndexSet> = vec![[5].into_iter().collect()];
    assert!(AlignedBitMatrix::from_sparse_rows(&rows, 1, 3).is_err());
}

#[test]
fn random_with_rng_clears_padding_across_word_boundaries() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    let mut rng = rand::rngs::StdRng::seed_from_u64(0x2026_1023);
    for columns in [1, 4, 63, 64, 65, 127, 128, 129, 192, 256, 320, 384, 448, 511, 512, 513] {
        let matrix = AlignedBitMatrix::random_with_rng(8, columns, &mut rng);
        let mut rebuilt = AlignedBitMatrix::zeros(8, columns);
        for row in 0..8 {
            assert!(
                matrix.row(row).support().all(|col| col < columns),
                "support out of bounds for columns={columns}"
            );
            for col in 0..columns {
                if matrix.get((row, col)) {
                    rebuilt.set((row, col), true);
                }
            }
            assert_eq!(
                matrix.row(row).weight(),
                rebuilt.row(row).weight(),
                "weight mismatch for columns={columns}"
            );
        }
        assert_eq!(matrix, rebuilt);
        if columns > BitBlock::BLOCK_BIT_LEN {
            let first_block_weight: usize = (0..8)
                .map(|row| {
                    (0..BitBlock::BLOCK_BIT_LEN)
                        .filter(|&col| matrix.get((row, col)))
                        .count()
                })
                .sum();
            assert!(
                first_block_weight > BitBlock::BLOCK_BIT_LEN,
                "leading 512-bit block was wiped for columns={columns} (weight={first_block_weight})"
            );
        }
        let mut h1 = DefaultHasher::new();
        let mut h2 = DefaultHasher::new();
        matrix.hash(&mut h1);
        rebuilt.hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish(), "hash mismatch for columns={columns}");
    }
}

#[test]
fn ones_clears_padding_across_word_boundaries() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    for columns in [1, 4, 63, 64, 65, 127, 128, 129, 192, 256, 320, 384, 448, 511, 512, 513] {
        let matrix = AlignedBitMatrix::ones(4, columns);
        let mut rebuilt = AlignedBitMatrix::zeros(4, columns);
        for row in 0..4 {
            assert_eq!(
                matrix.row(row).weight(),
                columns,
                "weight mismatch for columns={columns}"
            );
            assert_eq!(
                matrix.row(row).support().max(),
                Some(columns - 1),
                "max support mismatch for columns={columns}"
            );
            for col in 0..columns {
                assert!(matrix.get((row, col)));
                rebuilt.set((row, col), true);
            }
        }
        assert_eq!(matrix, rebuilt);
        let from_rows = AlignedBitMatrix::from_row_iter(
            (0..4)
                .map(|_| AlignedBitVec::ones(columns))
                .collect::<Vec<_>>()
                .iter()
                .map(AlignedBitVec::as_view),
            columns,
        );
        assert_eq!(from_rows.row(0).weight(), columns);
        assert_eq!(from_rows, rebuilt);
        let mut h1 = DefaultHasher::new();
        let mut h2 = DefaultHasher::new();
        matrix.hash(&mut h1);
        rebuilt.hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish(), "hash mismatch for columns={columns}");
    }
}
