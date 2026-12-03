use crate::BitLength;
use crate::matrix::Column;
use crate::matrix::{Axis, InversionError, SparseConversionError};
use crate::vec::IndexSet;
use crate::vec::{AlignedBitVec, AlignedBitView, AlignedBitViewMut};
use crate::vec::{BIT_BLOCK_WORD_COUNT, BitAccessor, BitBlock, Word};
use crate::{Bitwise, BitwiseMut, BitwisePair, BitwisePairMut, FromBits};
use rand::RngExt;
use sorted_iter::SortedIterator;
use sorted_iter::assume::AssumeSortedByItemExt;
use std::cmp::PartialEq;
use std::hash::Hash;
use std::iter::FromIterator;
use std::mem::size_of;
use std::ops::Index;
use std::ops::{Add, AddAssign, BitAnd, BitAndAssign, BitXor, BitXorAssign, Mul};

use std::str::FromStr;

/// Result of reduced row echelon form computation with transforms
#[derive(Debug, Clone)]
pub struct EchelonForm {
    /// The matrix in reduced row echelon form
    pub matrix: AlignedBitMatrix,
    /// Transform matrix T such that T * original = matrix
    pub transform: AlignedBitMatrix,
    /// Inverse transpose of the transform matrix
    pub transform_inv_t: AlignedBitMatrix,
    /// Column indices of the pivot positions (rank profile)
    pub pivots: Vec<usize>,
}

impl EchelonForm {
    #[must_use]
    pub fn new(mut matrix: AlignedBitMatrix) -> Self {
        let num_rows = matrix.row_count();
        let mut transform = AlignedBitMatrix::identity(num_rows);
        let mut transform_inv_t = AlignedBitMatrix::identity(num_rows);
        let mut pivot = pivot_of(&matrix, (0, 0));
        let mut rank_profile = Vec::<usize>::with_capacity(matrix.column_count());

        for row_index in 0..matrix.row_count() {
            if pivot.1 >= matrix.column_count() {
                break;
            }

            matrix.swap_rows(pivot.0, row_index);
            transform_inv_t.swap_rows(pivot.0, row_index);
            transform.swap_rows(pivot.0, row_index);

            pivot.0 = row_index;
            rank_profile.push(pivot.1);
            reduce_with_transforms(&mut matrix, &mut transform, &mut transform_inv_t, pivot);
            pivot = pivot_of(&matrix, (pivot.0 + 1, pivot.1 + 1));
        }

        Self {
            matrix,
            transform,
            transform_inv_t,
            pivots: rank_profile,
        }
    }

    /// Solve the linear system represented by this echelon form for a given right-hand side
    /// target.
    ///
    /// Given the original matrix A and right-hand side b, this solves Ax = b by finding
    /// the coefficients x.
    /// If the system has no solution (b is not in the column space of A), returns None.
    /// If the system has a solution, returns Some(AlignedBitVec).
    ///
    /// # Panics
    ///
    /// Panics if the target length exceeds the matrix column capacity.
    #[must_use]
    pub fn solve(&self, target: &AlignedBitView) -> Option<AlignedBitVec> {
        // Solve: A * x = target, or equivalently rref_matrix * x = transform * target.

        let transformed_target = &self.transform * target;
        solve_rref_system(&self.matrix, &self.pivots, &transformed_target.as_view())
    }

    /// Solve the linear system represented by the transpose of this echelon form for
    /// a given right-hand side target.
    ///
    /// Given the original matrix A and right-hand side b, this solves Aᵀx = b by finding
    /// the coefficients x.
    /// If the system has no solution (b is not in the row space of A), returns None.
    /// If the system has a solution, returns Some(AlignedBitVec).
    #[must_use]
    pub fn transpose_solve(&self, target: &AlignedBitView) -> Option<AlignedBitVec> {
        // Use A^T * x = b ⟺ x^T * A = b^T
        // and A = transform_inv * rref_matrix to get
        // (x^T * transform_inv) * rref_matrix = rhs^T.
        // First, solve y^T * rref_matrix = rhs^T for y^T.
        // Then use y^T =x^T transform_inv_t, or equivalently
        // y^T * transform = x^T.

        let rref_solution = transpose_solve_rref_system(&self.matrix, &self.pivots, target)?;
        Some(self.transform.right_multiply(&rref_solution.as_view()))
    }
}

fn solve_rref_system(matrix: &AlignedBitMatrix, pivots: &[usize], target: &AlignedBitView) -> Option<AlignedBitVec> {
    if (pivots.len()..target.len()).any(|row_index| target.index(row_index)) {
        return None;
    }

    let mut solution = AlignedBitVec::zeros(matrix.column_count());
    for (row_index, &column_index) in pivots.iter().enumerate() {
        if target.index(row_index) {
            solution.assign_index(column_index, true);
        }
    }
    Some(solution)
}

fn transpose_solve_rref_system(
    matrix: &AlignedBitMatrix,
    pivots: &[usize],
    target: &AlignedBitView,
) -> Option<AlignedBitVec> {
    let mut residual_target = AlignedBitVec::from_view(target);
    let mut solution = AlignedBitVec::zeros(matrix.row_count());

    for (row_index, column_index) in pivots.iter().enumerate() {
        if residual_target.index(*column_index) {
            let matrix_row = matrix.row(row_index);
            residual_target.bitxor_assign(&matrix_row);
            solution.assign_index(row_index, true);
        }
    }
    residual_target.is_zero().then_some(solution)
}

/// Minimum row and inner dimension before `AlignedBitMatrix::dot` switches from
/// direct row-XOR to M4RI (`super::m4ri::mul`).
///
/// ### Derivation
/// In `super::m4ri::mul(left, right)`:
/// - Each 8-bit inner stripe (`INNER_STRIPE_BITS = 8`) populates a Gray-code table of
///   `2^8 - 1 = 255` non-zero rows (`255 / 8 = 31.875` row XORs per inner-dimension bit),
///   plus `(1 / 8) * m * k` table-lookup row XORs, `left.transposed()`, and a
///   `4 * 256 = 1,024`-row `RowStripeTable` allocation (`SUPER_STRIPE_BITS = 32`).
/// - Direct row-XOR (`for pivot in left_row.support() { out_row ^= rhs.row(pivot); }`)
///   performs zero table allocations, zero matrix transposes, and on average `(1 / 2) * m * k`
///   row XORs on dense 50%-weight matrices (and fewer on sparse matrices).
///
/// Equating `(1 / 2) * m * k ≈ (255 / 8) * k + (1 / 8) * m * k + C_setup` gives an asymptotic
/// per-stripe slope crossover of `m = 255 / 3 = 85` rows, shifted to `n ≈ 144` (`4.5`
/// super-stripes) by the upfront `left.transposed()` and `1,024`-row table allocation
/// (measured single-core crossover: `70.3 µs` direct vs. `73.1 µs` M4RI at `n = 128`, and
/// `107.3 µs` direct vs. `95.7 µs` M4RI at `n = 160`).
const DIRECT_DOT_DIMENSION_THRESHOLD: usize = 144;

#[must_use]
#[derive(Eq)]
pub struct AlignedBitMatrix {
    blocks: Vec<BitBlock>,
    rows: Vec<*mut BitBlock>,
    column_count: usize,
}

impl Hash for AlignedBitMatrix {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        const WORD_BIT_COUNT: usize = size_of::<Word>() * 8;
        self.shape().hash(state);
        let full_word_count = self.column_count / WORD_BIT_COUNT;
        let remaining_bit_count = self.column_count % WORD_BIT_COUNT;
        for row in self.rows() {
            let row_words = crate::bit::bitblock::words(row.blocks);
            row_words[..full_word_count].hash(state);
            if remaining_bit_count != 0 {
                let mask = Word::MAX >> (WORD_BIT_COUNT - remaining_bit_count);
                (row_words[full_word_count] & mask).hash(state);
            }
        }
    }
}

unsafe impl Sync for AlignedBitMatrix {}

pub type Row<'life> = AlignedBitView<'life>; // should we use View in the name to indicate that it is a view and not a copy of a row ?
pub type MutableRow<'life> = AlignedBitViewMut<'life>; // should we use View in the name to indicate that it is a view and not a copy of a row ?

impl AlignedBitMatrix {
    pub fn with_shape(rows: usize, columns: usize) -> Self {
        Self::zeros(rows, columns)
    }

    pub fn zeros(row_count: usize, column_count: usize) -> Self {
        let rowstride = Self::rowstride_of(column_count);
        let buffer = vec![BitBlock::default(); row_count * rowstride];
        Self::from_blocks(buffer, (row_count, column_count))
    }

    pub fn ones(row_count: usize, column_count: usize) -> Self {
        let rowstride = Self::rowstride_of(column_count);
        let buffer = vec![BitBlock::ones(); row_count * rowstride];
        let mut result = Self::from_blocks(buffer, (row_count, column_count));
        result.clear_excess_bits();
        result
    }

    pub fn identity(dimension: usize) -> Self {
        let mut res = Self::zeros(dimension, dimension);
        for index in 0..dimension {
            res.set((index, index), true);
        }
        res
    }

    /// Generate a random invertible square matrix.
    /// The matrix is **not guaranteed to be uniformly distributed**.
    ///
    /// The method starts with an identity matrix and applies a series of random row operations
    /// (row additions and row swaps). This ensures that
    /// the resulting matrix is always invertible.
    ///
    /// The number of random row operations is chosen to be proportional to the square of the dimension,
    /// which provides a good balance between randomness and performance for typical use cases.
    pub fn random_invertible(dimension: usize, rng: &mut impl rand::RngExt) -> Self {
        let mut matrix = Self::identity(dimension);
        for _ in 0..3 * dimension.pow(2) {
            let from_index = rng.random_range(0..dimension);
            let to_index = rng.random_range(0..dimension);
            if from_index != to_index {
                matrix.add_into_row(to_index, from_index);
            }
        }
        for _ in 0..dimension.pow(2) {
            let from_index = rng.random_range(0..dimension);
            let to_index = rng.random_range(0..dimension);
            matrix.swap_rows(from_index, to_index);
        }
        matrix
    }

    pub fn from_row_iter<'life>(iter: impl ExactSizeIterator<Item = AlignedBitView<'life>>, columns: usize) -> Self {
        let rows = iter.len();
        let mut matrix = Self::zeros(rows, columns);
        for (row_from, mut row_to) in std::iter::zip(iter, matrix.row_iterator_mut(0..rows)) {
            row_to.assign(&row_from);
        }
        matrix.clear_excess_bits();
        matrix
    }

    pub fn from_iter<Row, Rows>(iter: Rows, column_count: usize) -> Self
    where
        Row: IntoIterator<Item = bool>,
        Rows: IntoIterator<Item = Row>,
    {
        let rowstride = Self::rowstride_of(column_count);
        let mut buffer = Vec::<BitBlock>::new();
        let mut row_count = 0;
        for row in iter {
            let row_start = buffer.len();
            buffer.resize(row_start + rowstride, BitBlock::default());
            let row_words = crate::bit::bitblock::words_mut(&mut buffer[row_start..]);
            let mut row_iter = row.into_iter();
            let mut written = 0;
            let mut exhausted = false;
            for word in row_words {
                if written >= column_count || exhausted {
                    break;
                }
                let bits_in_word = (column_count - written).min(Word::BITS as usize);
                let mut value = 0u64;
                for bit_index in 0..bits_in_word {
                    let Some(bit) = row_iter.next() else {
                        exhausted = true;
                        break;
                    };
                    value |= u64::from(bit) << bit_index;
                }
                *word = value;
                written += bits_in_word;
            }
            if !exhausted {
                row_iter.for_each(drop);
            }
            row_count += 1;
        }
        Self::from_blocks(buffer, (row_count, column_count))
    }

    pub fn with_value(value: bool, shape: (usize, usize)) -> Self {
        if value {
            Self::ones(shape.0, shape.1)
        } else {
            Self::zeros(shape.0, shape.1)
        }
    }

    /// Create a random bit matrix with the given dimensions.
    ///
    /// Uses `rand::rng()` for random number generation.
    pub fn random(rows: usize, columns: usize) -> Self {
        Self::random_with_rng(rows, columns, &mut rand::rng())
    }

    /// Create a random bit matrix with the given dimensions using a provided RNG.
    ///
    /// Efficiently generates random bits by filling u64 words directly.
    /// Bits beyond `columns` in each row are guaranteed to be zero.
    pub fn random_with_rng<R: RngExt>(rows: usize, columns: usize, rng: &mut R) -> Self {
        let mut result = Self::zeros(rows, columns);

        if result.blocks.is_empty() {
            return result;
        }

        let total_words = result.blocks.len() * BIT_BLOCK_WORD_COUNT;
        let words: &mut [Word] =
            unsafe { std::slice::from_raw_parts_mut(result.blocks.as_mut_ptr().cast::<Word>(), total_words) };
        rng.fill(words);
        result.clear_excess_bits();

        result
    }

    pub(super) fn clear_excess_bits(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        let columns = self.column_count;
        let excess_bits = columns % BitBlock::BLOCK_BIT_LEN;
        if excess_bits > 0 {
            let rows = self.row_count();
            let total_words = self.blocks.len() * BIT_BLOCK_WORD_COUNT;
            let words: &mut [Word] =
                unsafe { std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast::<Word>(), total_words) };
            let mask = (1u64 << (columns % Word::BITS as usize)) - 1;
            let words_to_keep = columns / Word::BITS as usize;
            let first_zero_word = words_to_keep + usize::from(mask != 0);
            let rowstride_words = Self::rowstride_of(columns) * BIT_BLOCK_WORD_COUNT;
            for row in 0..rows {
                let row_start = row * rowstride_words;
                if mask != 0 {
                    words[row_start + words_to_keep] &= mask;
                }
                for word in &mut words[row_start + first_zero_word..row_start + rowstride_words] {
                    *word = 0;
                }
            }
        }
    }

    /// View the matrix data as a flat slice of words (u64).
    #[must_use]
    pub fn as_words(&self) -> &[Word] {
        unsafe {
            std::slice::from_raw_parts(
                self.blocks.as_ptr().cast::<Word>(),
                self.blocks.len() * BIT_BLOCK_WORD_COUNT,
            )
        }
    }

    /// View the matrix data as a byte slice (native endianness).
    /// Use for fast serialization when endianness is known to match.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                self.blocks.as_ptr().cast::<u8>(),
                self.blocks.len() * std::mem::size_of::<BitBlock>(),
            )
        }
    }

    /// Deserialize a matrix from a flat vector of words.
    /// The words should have been produced by `as_words`.
    ///
    /// # Panics
    ///
    /// Panics if `words.len()` is not a multiple of `BIT_BLOCK_WORD_COUNT`.
    pub fn from_words(words: &[Word], column_count: usize) -> Self {
        assert!(
            words.len().is_multiple_of(BIT_BLOCK_WORD_COUNT),
            "words length {} must be a multiple of BIT_BLOCK_WORD_COUNT ({})",
            words.len(),
            BIT_BLOCK_WORD_COUNT
        );

        let rowstride = Self::rowstride_of(column_count);
        let block_count = words.len() / BIT_BLOCK_WORD_COUNT;
        let row_count = block_count / rowstride;

        let blocks: Vec<BitBlock> = words
            .chunks_exact(BIT_BLOCK_WORD_COUNT)
            .map(|chunk| {
                let arr: [u64; BIT_BLOCK_WORD_COUNT] = chunk.try_into().unwrap();
                BitBlock::from(arr)
            })
            .collect();

        let mut result = Self::from_blocks(blocks, (row_count, column_count));
        result.clear_excess_bits();
        result
    }

    /// Deserialize a matrix from bytes (native endianness).
    /// Use for fast deserialization when endianness is known to match.
    ///
    /// # Panics
    ///
    /// Panics if `data.len()` is not a multiple of `size_of::<BitBlock>()`.
    pub fn from_bytes(data: &[u8], column_count: usize) -> Self {
        let block_size = std::mem::size_of::<BitBlock>();
        assert!(
            data.len().is_multiple_of(block_size),
            "bytes length {} must be a multiple of BitBlock size ({})",
            data.len(),
            block_size
        );

        let block_count = data.len() / block_size;
        let rowstride = Self::rowstride_of(column_count);
        let row_count = block_count / rowstride;

        let blocks: Vec<BitBlock> = data
            .chunks_exact(block_size)
            .map(|chunk| {
                let mut block = BitBlock::default();
                for (i, word_bytes) in chunk.chunks_exact(8).enumerate() {
                    block.blocks[i] = u64::from_ne_bytes(word_bytes.try_into().unwrap());
                }
                block
            })
            .collect();

        let mut result = Self::from_blocks(blocks, (row_count, column_count));
        result.clear_excess_bits();
        result
    }

    fn from_blocks(mut buffer: Vec<BitBlock>, shape: (usize, usize)) -> Self {
        let rows = Self::rows_of(buffer.as_mut_slice(), shape.0);
        Self::from_blocks_and_rows(buffer, shape, rows)
    }

    fn from_blocks_and_rows(buffer: Vec<BitBlock>, shape: (usize, usize), rows: Vec<*mut BitBlock>) -> Self {
        let matrix = Self {
            blocks: buffer,
            rows,
            column_count: shape.1,
        };
        debug_assert!(matrix.is_aligned());
        matrix
    }

    /// Creates a matrix from sparse column descriptions.
    ///
    /// # Errors
    ///
    /// Returns an error if `columns.len() > column_count` or if any column
    /// contains a row index ≥ `row_count`.
    pub fn from_sparse_columns(
        columns: &[IndexSet],
        row_count: usize,
        column_count: usize,
    ) -> Result<Self, SparseConversionError> {
        if columns.len() > column_count {
            return Err(SparseConversionError::TooManyEntries {
                axis: Axis::Column,
                provided: columns.len(),
                declared: column_count,
            });
        }
        let mut matrix = Self::zeros(row_count, column_count);
        for (col_idx, col) in columns.iter().enumerate() {
            for row_idx in col.support() {
                if row_idx >= row_count {
                    return Err(SparseConversionError::IndexOutOfBounds {
                        axis: Axis::Row,
                        index: row_idx,
                        bound: row_count,
                    });
                }
                matrix.set((row_idx, col_idx), true);
            }
        }
        Ok(matrix)
    }

    /// Creates a matrix from sparse row descriptions.
    ///
    /// This mirrors `from_sparse_columns` with the axes swapped rather than
    /// delegating to it through a transpose, so that neither constructor pays
    /// for an extra allocation and transpose pass at runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows.len() > row_count` or if any row contains a
    /// column index ≥ `column_count`.
    pub fn from_sparse_rows(
        rows: &[IndexSet],
        row_count: usize,
        column_count: usize,
    ) -> Result<Self, SparseConversionError> {
        if rows.len() > row_count {
            return Err(SparseConversionError::TooManyEntries {
                axis: Axis::Row,
                provided: rows.len(),
                declared: row_count,
            });
        }
        let mut matrix = Self::zeros(row_count, column_count);
        for (row_idx, row) in rows.iter().enumerate() {
            for col_idx in row.support() {
                if col_idx >= column_count {
                    return Err(SparseConversionError::IndexOutOfBounds {
                        axis: Axis::Column,
                        index: col_idx,
                        bound: column_count,
                    });
                }
                matrix.set((row_idx, col_idx), true);
            }
        }
        Ok(matrix)
    }

    #[must_use]
    pub fn sparse_columns(&self) -> Vec<IndexSet> {
        let mut columns = vec![Vec::new(); self.column_count()];
        for (row_index, row) in self.rows().enumerate() {
            for column_index in row.support() {
                columns[column_index].push(row_index);
            }
        }
        columns.into_iter().map(IndexSet::from_strictly_increasing).collect()
    }

    /// Decomposes the matrix into the column indices of each set bit, by row.
    ///
    /// This reads the rows directly rather than reusing `sparse_columns` on a
    /// transpose, so that neither accessor pays for an extra allocation and
    /// transpose pass at runtime.
    #[must_use]
    pub fn sparse_rows(&self) -> Vec<IndexSet> {
        self.rows().map(|row| IndexSet::from_bits(&row)).collect()
    }

    #[must_use]
    pub fn is_zero(&self) -> bool {
        let zero = BitBlock::default();
        for block in &self.blocks {
            if *block != zero {
                return false;
            }
        }
        true
    }

    fn is_aligned(&self) -> bool {
        let alignment = (self.blocks.as_ptr() as usize) % size_of::<BitBlock>();
        if alignment != 0 {
            return false;
        }
        for row in &self.rows {
            let alignment = (*row as usize) % size_of::<BitBlock>();
            if alignment != 0 {
                return false;
            }
        }
        true
    }

    fn rowstride(&self) -> usize {
        Self::rowstride_of(self.column_count)
    }

    pub(super) fn rowstride_of(column_count: usize) -> usize {
        let rowstride = column_count / BitBlock::BLOCK_BIT_LEN;
        let adjustment = !column_count.is_multiple_of(BitBlock::BLOCK_BIT_LEN);
        rowstride + usize::from(adjustment)
    }

    fn rows_of(blocks: &mut [BitBlock], row_count: usize) -> Vec<*mut BitBlock> {
        let mut rows = Vec::<*mut BitBlock>::new();
        let rowstride = blocks.len().checked_div(row_count).unwrap_or(0);
        if rowstride == 0 {
            rows = vec![blocks.as_mut_ptr(); row_count];
        } else {
            for row in blocks.chunks_exact_mut(rowstride) {
                rows.push(row.as_mut_ptr());
            }
        }
        rows
    }

    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn column_count(&self) -> usize {
        self.column_count
    }

    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.row_count(), self.column_count())
    }

    #[must_use]
    pub fn capacity(&self) -> (usize, usize) {
        (self.row_count(), self.rowstride() * BitBlock::BLOCK_BIT_LEN)
    }

    /// Resize the matrix to new dimensions, preserving existing data.
    /// New rows/columns are filled with zeros.
    pub fn resize(&mut self, new_rows: usize, new_cols: usize) {
        let old_rows = self.row_count();
        let old_cols = self.column_count();

        if new_rows == old_rows && new_cols == old_cols {
            return;
        }

        let mut new_matrix = Self::zeros(new_rows, new_cols);
        let copy_rows = old_rows.min(new_rows);
        let copy_cols = old_cols.min(new_cols);
        for r in 0..copy_rows {
            new_matrix.row_mut(r).assign_with_offset(&self.row(r), 0, copy_cols);
        }

        *self = new_matrix;
    }

    pub fn row(&self, index: usize) -> Row<'_> {
        Row {
            blocks: unsafe { std::slice::from_raw_parts(&raw const (*self.rows[index]), self.block_count()) },
        }
    }

    #[must_use]
    pub fn rows(&self) -> impl ExactSizeIterator<Item = Row<'_>> {
        self.row_iterator(0..self.row_count())
    }

    pub fn row_iterator(
        &self,
        index_iterator: impl ExactSizeIterator<Item = usize>,
    ) -> impl ExactSizeIterator<Item = Row<'_>> {
        index_iterator.map(|index| self.row(index))
    }

    pub fn row_iterator_mut(
        &mut self,
        index_iterator: impl ExactSizeIterator<Item = usize>,
    ) -> impl ExactSizeIterator<Item = MutableRow<'_>> {
        index_iterator.map(|index| self.build_mutable_row(index))
    }

    pub fn row_mut(&mut self, index: usize) -> MutableRow<'_> {
        self.build_mutable_row(index)
    }

    #[inline]
    fn block_count(&self) -> usize {
        let mut block_count = self.column_count() / BitBlock::BLOCK_BIT_LEN;
        if !self.column_count().is_multiple_of(BitBlock::BLOCK_BIT_LEN) {
            block_count += 1;
        }
        block_count
    }

    #[inline]
    fn build_mutable_row(&self, index: usize) -> MutableRow<'_> {
        let ptr = self.rows[index];
        MutableRow {
            blocks: unsafe { std::slice::from_raw_parts_mut(&raw mut (*ptr), self.block_count()) },
        }
    }

    pub fn rows_mut(&mut self, index: usize, index2: usize) -> (MutableRow<'_>, MutableRow<'_>) {
        (self.build_mutable_row(index), self.build_mutable_row(index2))
    }

    #[inline]
    pub fn rows2_mut(&mut self, index: (usize, usize)) -> (MutableRow<'_>, MutableRow<'_>) {
        (self.build_mutable_row(index.0), self.build_mutable_row(index.1))
    }

    pub fn rows2(&self, index: (usize, usize)) -> (Row<'_>, Row<'_>) {
        (self.row(index.0), self.row(index.1))
    }

    /// # Safety
    /// Does not check if all indexes are distinct
    #[inline]
    pub unsafe fn rows4_mut(
        &mut self,
        index: (usize, usize, usize, usize),
    ) -> (MutableRow<'_>, MutableRow<'_>, MutableRow<'_>, MutableRow<'_>) {
        (
            self.build_mutable_row(index.0),
            self.build_mutable_row(index.1),
            self.build_mutable_row(index.2),
            self.build_mutable_row(index.3),
        )
    }

    /// # Safety
    /// Does not check if all indexes are distinct
    #[inline]
    pub unsafe fn rows8_mut(&mut self, index: crate::Tuple8<usize>) -> crate::Tuple8<MutableRow<'_>> {
        (
            self.build_mutable_row(index.0),
            self.build_mutable_row(index.1),
            self.build_mutable_row(index.2),
            self.build_mutable_row(index.3),
            self.build_mutable_row(index.4),
            self.build_mutable_row(index.5),
            self.build_mutable_row(index.6),
            self.build_mutable_row(index.7),
        )
    }

    #[must_use]
    pub fn column(&self, index: usize) -> Column<'_> {
        let block_index = index / BitBlock::BLOCK_BIT_LEN;
        let bit_index = index % BitBlock::BLOCK_BIT_LEN;
        Column {
            rows: &self.rows,
            accessor: BitAccessor::for_index::<BitBlock>(bit_index),
            block_index,
        }
    }

    #[must_use]
    pub fn columns(&self) -> impl ExactSizeIterator<Item = Column<'_>> {
        let indexes = 0..self.column_count();
        indexes.map(|index| self.column(index))
    }

    /// # Panics
    ///
    /// Will panic if index out of range
    pub fn set(&mut self, index: (usize, usize), to: bool) {
        assert!(index.0 < self.row_count() && index.1 < self.column_count());
        unsafe { self.set_unchecked(index, to) };
    }

    /// # Safety
    /// Dose not check if index is out of bounds
    pub unsafe fn set_unchecked(&mut self, index: (usize, usize), to: bool) {
        let (block, bit_index) = self.block_index_of_mut(index);
        block.assign_index(bit_index, to);
    }

    /// # Panics
    ///
    /// Will panic if index out of range
    #[must_use]
    pub fn get(&self, index: (usize, usize)) -> bool {
        assert!(index.0 < self.row_count() && index.1 < self.column_count());
        unsafe { self.get_unchecked(index) }
    }

    /// # Safety
    /// Does not check if index is out of bounds
    #[must_use]
    pub unsafe fn get_unchecked(&self, index: (usize, usize)) -> bool {
        let (block, bit_index) = self.block_index_of(index);
        block.index(bit_index)
    }

    /// Toggle the bit at the given (row, column) index.
    ///
    /// This is more efficient than `row_mut(row).negate_index(col)` as it
    /// avoids creating a row view.
    ///
    /// # Panics
    ///
    /// Will panic if index is out of range.
    pub fn negate(&mut self, index: (usize, usize)) {
        assert!(index.0 < self.row_count() && index.1 < self.column_count());
        unsafe { self.negate_unchecked(index) };
    }

    /// Toggle the bit at the given (row, column) index without bounds checking.
    ///
    /// # Safety
    ///
    /// Does not check if index is out of bounds.
    pub unsafe fn negate_unchecked(&mut self, index: (usize, usize)) {
        let (block, bit_index) = self.block_index_of_mut(index);
        block.negate_index(bit_index);
    }

    pub fn echelonize(&mut self) -> Vec<usize> {
        let mut pivot = pivot_of(self, (0, 0));
        let mut rank_profile = Vec::<usize>::with_capacity(self.column_count());

        for row_index in 0..self.row_count() {
            if pivot.1 >= self.column_count() {
                break;
            }
            self.swap_rows(pivot.0, row_index);
            pivot.0 = row_index;
            rank_profile.push(pivot.1);
            reduce(self, pivot);
            pivot = pivot_of(self, (pivot.0 + 1, pivot.1 + 1));
        }
        rank_profile
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.clone().echelonize().len()
    }

    /// Computes a basis for `V ∩ W` where `V` and `W` are the row spaces of
    /// `self` (= `A`) and `other` (= `B`) respectively.
    ///
    /// A vector `u` lies in `V ∩ W` iff `u = αᵀ A = βᵀ B` for some vectors
    /// `α ∈ 𝔽₂^{r_A}` and `β ∈ 𝔽₂^{r_B}`, where `r_A` and `r_B` are,
    /// respectively, the ranks of `A` and `B`.  Adding the previous two
    /// identities for `u` over `𝔽₂`, gives us `αᵀ A + βᵀ B = 0`, i.e., the
    /// vector `[αᵀ | βᵀ]` lies in the left kernel (i.e., the kernel of the
    /// transpose) of
    ///              ⎡A⎤
    /// M = [A; B] = ⎢ ⎥.
    ///              ⎣B⎦
    ///
    /// We compute `V ∩ W = π_A(ker(Mᵀ)) A`, where `π_A` is the projection
    /// onto the first block component:
    ///   1. Stack `M = [A; B]`, dimensions `(r_A + r_B) × n`.
    ///   2. Echelonize `M` with transformation `T` (so `T M = RREF(M)`).
    ///   3. Rows of `T` beyond the rank are a basis for `ker(Mᵀ)`.
    ///   4. Extract their first `r_A` entries (the α-coefficients).
    ///   5. Multiply by `A` to obtain vectors in `V ∩ W`.
    ///   6. Echelonize the result to get a proper basis.
    ///
    /// Cost: `𝒪((r_A + r_B)² · n)` when `r_A + r_B ≪ n`.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `other` have different column counts.
    pub fn row_space_intersection_with(&self, other: &AlignedBitMatrix) -> AlignedBitMatrix {
        assert_eq!(
            self.column_count(),
            other.column_count(),
            "Matrices must have the same number of columns (same ambient space)"
        );

        if self.row_count() == 0 || other.row_count() == 0 {
            return AlignedBitMatrix::zeros(0, self.column_count());
        }

        // M = [A; B], dimensions (r_A + r_B) × n.
        let stacked = row_stacked([self, other]);

        // T M = RREF(M).  Rows rank..total of T are a basis for ker(Mᵀ).
        let echelon = EchelonForm::new(stacked);
        let rank = echelon.pivots.len();
        let total = self.row_count() + other.row_count();

        if rank == total {
            return AlignedBitMatrix::zeros(0, self.column_count());
        }

        // Extract the α-parts (first r_A columns) of the dependency rows.
        let dep_rows: Vec<usize> = (rank..total).collect();
        let alpha_cols: Vec<usize> = (0..self.row_count()).collect();
        let alphas = echelon.transform.submatrix(&dep_rows, &alpha_cols);

        // V ∩ W = { αᵀ A : [αᵀ | βᵀ] ∈ ker(Mᵀ) }.
        // The product may contain linearly dependent rows; echelonize to
        // obtain a proper basis.
        let mut result = alphas.dot(self);
        let pivots = result.echelonize();
        let basis_rows: Vec<usize> = (0..pivots.len()).collect();
        let all_cols: Vec<usize> = (0..result.column_count()).collect();
        result.submatrix(&basis_rows, &all_cols)
    }

    pub fn transposed(&self) -> Self {
        const TILE_SIZE: usize = 64;
        use crate::matrix::transpose_kernel::transpose_64x64_inplace;

        let mut res = Self::with_shape(self.column_count(), self.row_count());
        let (full_row_blocks, remainder_rows) = (self.row_count() / TILE_SIZE, self.row_count() % TILE_SIZE);
        let (full_col_blocks, remainder_cols) = (self.column_count() / TILE_SIZE, self.column_count() % TILE_SIZE);

        // Fast path: transpose every 64x64 tile using the specialized kernel.
        let mut tile = [0u64; 64];
        for block_row in 0..full_row_blocks {
            for block_col in 0..full_col_blocks {
                read_64x64_tile(self, block_row, block_col, &mut tile);
                transpose_64x64_inplace(&mut tile);
                write_64x64_tile(&mut res, block_row, block_col, &tile);
            }
        }

        // Columns beyond the last full 64-wide tile: process them a block of 64 rows at a time.
        if remainder_cols > 0 {
            let mut tile = [0u64; 64];
            for block_row in 0..full_row_blocks {
                read_64x64_tile(self, block_row, full_col_blocks, &mut tile);
                transpose_64x64_inplace(&mut tile);
                write_64x64_tile_partial(&mut res, block_row, full_col_blocks, &tile, remainder_cols);
            }
        }

        if remainder_rows > 0 {
            // Rows beyond the last full 64-high tile for every fully processed column block.
            for block_col in 0..full_col_blocks {
                let mut tile = [0u64; 64];
                read_64x64_tile_partial(self, full_row_blocks, block_col, &mut tile, remainder_rows);
                transpose_64x64_inplace(&mut tile);
                write_64x64_tile(&mut res, full_row_blocks, block_col, &tile);
            }

            // Bottom-right corner where both row and column remainders are present.
            if remainder_cols > 0 {
                let mut tile = [0u64; 64];
                read_64x64_tile_partial(self, full_row_blocks, full_col_blocks, &mut tile, remainder_rows);
                transpose_64x64_inplace(&mut tile);
                write_64x64_tile_partial(&mut res, full_row_blocks, full_col_blocks, &tile, remainder_cols);
            }
        }

        res
    }

    #[must_use]
    pub(super) fn row_words(&self, index: usize) -> &[u64] {
        use crate::bit::bitblock::BIT_BLOCK_WORD_COUNT;
        let block_ptr = self.rows[index];
        let block_count = self.block_count();
        let word_ptr = block_ptr.cast_const().cast::<u64>();
        let word_len = block_count * BIT_BLOCK_WORD_COUNT;
        unsafe { std::slice::from_raw_parts(word_ptr, word_len) }
    }

    #[must_use]
    pub(super) fn row_words_mut(&mut self, index: usize) -> &mut [u64] {
        use crate::bit::bitblock::BIT_BLOCK_WORD_COUNT;
        let block_ptr = self.rows[index];
        let block_count = self.block_count();
        let word_ptr = block_ptr.cast::<u64>();
        let word_len = block_count * BIT_BLOCK_WORD_COUNT;
        unsafe { std::slice::from_raw_parts_mut(word_ptr, word_len) }
    }

    pub fn submatrix(&self, rows: &[usize], columns: &[usize]) -> Self {
        let mut res = Self::with_shape(rows.len(), columns.len());
        if let Some(&first_column) = columns.first()
            && columns.windows(2).all(|pair| pair[1] == pair[0].wrapping_add(1))
            && first_column
                .checked_add(columns.len())
                .is_some_and(|end| end <= self.column_count())
        {
            for (row_index, &row) in rows.iter().enumerate() {
                res.row_mut(row_index)
                    .assign_from_interval(&self.row(row), first_column, columns.len());
            }
            return res;
        }
        for (row_index, &row) in rows.iter().enumerate() {
            for (column_index, &column) in columns.iter().enumerate() {
                res.set((row_index, column_index), self[(row, column)]);
            }
        }
        res
    }

    /// # Panics
    ///
    /// Will panic if matrix is not invertible
    pub fn inverted(&self) -> AlignedBitMatrix {
        self.try_inverted().unwrap_or_else(|error| panic!("{error}"))
    }

    /// # Errors
    ///
    /// Returns an error if the matrix is not square or not invertible.
    pub fn try_inverted(&self) -> Result<AlignedBitMatrix, InversionError> {
        if self.column_count() != self.row_count() {
            return Err(InversionError::NotSquare {
                row_count: self.row_count(),
                column_count: self.column_count(),
            });
        }
        let echelon_form = EchelonForm::new(self.clone());
        if echelon_form.pivots.len() != self.row_count() {
            return Err(InversionError::Singular);
        }
        debug_assert_eq!(
            self * &echelon_form.transform,
            AlignedBitMatrix::identity(self.row_count())
        );
        Ok(echelon_form.transform)
    }

    pub fn swap_rows(&mut self, left_row_index: usize, right_row_index: usize) {
        self.rows.swap(left_row_index, right_row_index);
    }

    /// Swaps two columns in place.
    ///
    /// # Panics
    ///
    /// Panics if the matrix has at least one row and either column index is out of bounds.
    pub fn swap_columns(&mut self, left_column_index: usize, right_column_index: usize) {
        if self.row_count() == 0 {
            return;
        }
        assert!(left_column_index < self.column_count() && right_column_index < self.column_count());
        if left_column_index == right_column_index {
            return;
        }
        let left_word = left_column_index / (Word::BITS as usize);
        let left_bit = left_column_index % (Word::BITS as usize);
        let right_word = right_column_index / (Word::BITS as usize);
        let right_bit = right_column_index % (Word::BITS as usize);
        for row_index in 0..self.row_count() {
            let words = self.row_words_mut(row_index);
            let diff = ((words[left_word] >> left_bit) ^ (words[right_word] >> right_bit)) & 1;
            words[left_word] ^= diff << left_bit;
            words[right_word] ^= diff << right_bit;
        }
    }

    pub fn permute_rows(&mut self, permutation: &[usize]) {
        let old_rows = self.rows.clone();
        for index in 0..permutation.len() {
            self.rows[index] = old_rows[permutation[index]];
        }
    }

    pub fn add_into_row(&mut self, to_index: usize, from_index: usize) {
        let mut to_block = self.rows[to_index];
        let mut from_block = self.rows[from_index];
        for _ in 0..self.rowstride() {
            unsafe {
                BitwisePairMut::bitxor_assign(&mut *to_block, &*from_block);
                to_block = to_block.add(1);
                from_block = from_block.add(1);
            }
        }
    }

    /// # Panics
    ///
    /// Will panic if matrix dimensions are incompatible
    pub fn dot(&self, rhs: &AlignedBitMatrix) -> AlignedBitMatrix {
        assert_eq!(self.column_count(), rhs.row_count());
        let inner_dimension = self.column_count();
        if self.row_count() < DIRECT_DOT_DIMENSION_THRESHOLD || inner_dimension < DIRECT_DOT_DIMENSION_THRESHOLD {
            let rows = self.row_count();
            let columns = rhs.column_count();
            let mut result = AlignedBitMatrix::zeros(rows, columns);
            for row_index in 0..rows {
                let left_row = self.row(row_index);
                let mut out_row = result.row_mut(row_index);
                for pivot in left_row.support().take_while(|&pivot| pivot < inner_dimension) {
                    out_row.bitxor_assign(&rhs.row(pivot));
                }
            }
            result.clear_excess_bits();
            result
        } else {
            super::m4ri::mul(self, rhs)
        }
    }

    /// # Panics
    /// Will panic if the bitview dimensions are incompatible.
    pub fn right_multiply(&self, left: &AlignedBitView) -> AlignedBitVec {
        assert!(left.len() >= self.row_count());
        let mut result = AlignedBitVec::zeros(self.column_count());
        for row_index in left.support() {
            let row = self.row(row_index);
            result.bitxor_assign(&row);
        }
        result
    }

    fn block_index_of_mut(&mut self, index: (usize, usize)) -> (&mut BitBlock, usize) {
        let column_block = index.1 / BitBlock::BLOCK_BIT_LEN;
        let column_remainder = index.1 % BitBlock::BLOCK_BIT_LEN;
        let bit_index = column_remainder % BitBlock::BLOCK_BIT_LEN;
        unsafe {
            let block = self.rows[index.0].add(column_block);
            (&mut *block, bit_index)
        }
    }

    fn block_index_of(&self, index: (usize, usize)) -> (&BitBlock, usize) {
        let column_block = index.1 / BitBlock::BLOCK_BIT_LEN;
        let column_remainder = index.1 % BitBlock::BLOCK_BIT_LEN;
        let bit_index = column_remainder % BitBlock::BLOCK_BIT_LEN;
        unsafe {
            let block = self.rows[index.0].add(column_block);
            (&*block, bit_index)
        }
    }
}

#[inline]
fn write_64x64_tile(matrix: &mut AlignedBitMatrix, block_row: usize, block_col: usize, tile: &[u64; 64]) {
    for (offset, &value) in tile.iter().enumerate() {
        let dest_words = matrix.row_words_mut(block_col * 64 + offset);
        dest_words[block_row] = value;
    }
}

#[inline]
fn write_64x64_tile_partial(
    matrix: &mut AlignedBitMatrix,
    block_row: usize,
    block_col: usize,
    tile: &[u64; 64],
    column_count: usize,
) {
    for (offset, &value) in tile.iter().enumerate().take(column_count) {
        let dest_words = matrix.row_words_mut(block_col * 64 + offset);
        dest_words[block_row] = value;
    }
}

#[inline]
fn read_64x64_tile(matrix: &AlignedBitMatrix, block_row: usize, block_col: usize, tile: &mut [u64; 64]) {
    for (offset, word) in tile.iter_mut().enumerate() {
        let src_words = matrix.row_words(block_row * 64 + offset);
        *word = src_words[block_col];
    }
}

#[inline]
fn read_64x64_tile_partial(
    matrix: &AlignedBitMatrix,
    block_row: usize,
    block_col: usize,
    tile: &mut [u64; 64],
    row_count: usize,
) {
    for (offset, word) in tile.iter_mut().enumerate().take(row_count) {
        let src_words = matrix.row_words(block_row * 64 + offset);
        *word = src_words[block_col];
    }
}

unsafe impl Send for AlignedBitMatrix {}

impl Clone for AlignedBitMatrix {
    fn clone(&self) -> Self {
        let mut blocks = self.blocks.clone();
        let mut rows = Vec::<*mut BitBlock>::new();
        let offset = unsafe { blocks.as_mut_ptr().offset_from(self.blocks.as_ptr()) };
        for row in &self.rows {
            rows.push(unsafe { row.offset(offset) });
        }
        AlignedBitMatrix::from_blocks_and_rows(blocks, self.shape(), rows)
    }
}

impl Index<[usize; 2]> for AlignedBitMatrix {
    type Output = bool;

    fn index(&self, index: [usize; 2]) -> &Self::Output {
        &self[(index[0], index[1])]
    }
}

impl Index<(usize, usize)> for AlignedBitMatrix {
    type Output = bool;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        if self.get(index) {
            return &true;
        }
        &false
    }
}

impl PartialEq for AlignedBitMatrix {
    fn eq(&self, other: &Self) -> bool {
        if self.shape() != other.shape() {
            return false;
        }
        let full_words = self.column_count / Word::BITS as usize;
        let rem_bits = self.column_count % Word::BITS as usize;
        let tail_mask = ((1 as Word) << rem_bits) - 1;
        for irow in 0..self.row_count() {
            let lw = self.row_words(irow);
            let rw = other.row_words(irow);
            if lw[..full_words] != rw[..full_words] {
                return false;
            }
            if rem_bits > 0 && ((lw[full_words] ^ rw[full_words]) & tail_mask) != 0 {
                return false;
            }
        }
        true
    }
}

impl AddAssign<&AlignedBitMatrix> for AlignedBitMatrix {
    fn add_assign(&mut self, other: &AlignedBitMatrix) {
        assert_eq!(self.shape(), other.shape());
        for index in 0..self.row_count() {
            self.row_mut(index).bitxor_assign(&other.row(index));
        }
    }
}

impl Add for &AlignedBitMatrix {
    type Output = AlignedBitMatrix;

    fn add(self, other: Self) -> Self::Output {
        let mut clone = (*self).clone();
        clone += other;
        clone
    }
}

impl BitXor for &AlignedBitMatrix {
    type Output = AlignedBitMatrix;

    fn bitxor(self, other: Self) -> Self::Output {
        self.add(other)
    }
}

impl BitXorAssign<&AlignedBitMatrix> for AlignedBitMatrix {
    fn bitxor_assign(&mut self, other: &AlignedBitMatrix) {
        self.add_assign(other);
    }
}

impl BitAndAssign<&AlignedBitMatrix> for AlignedBitMatrix {
    fn bitand_assign(&mut self, other: &Self) {
        assert_eq!(self.shape(), other.shape());
        for index in 0..self.row_count() {
            self.row_mut(index).bitand_assign(&other.row(index));
        }
    }
}

impl BitAnd for &AlignedBitMatrix {
    type Output = AlignedBitMatrix;

    fn bitand(self, other: Self) -> Self::Output {
        let mut clone = (*self).clone();
        clone &= other;
        clone
    }
}

impl Mul for &AlignedBitMatrix {
    type Output = AlignedBitMatrix;

    fn mul(self, other: Self) -> Self::Output {
        self.dot(other)
    }
}

impl AlignedBitMatrix {
    /// Compute `self * other^T`.
    ///
    /// # Panics
    ///
    /// Panics if `self.column_count() != other.column_count()`.
    pub fn mul_transpose(&self, other: &Self) -> Self {
        self.dot(&other.transposed())
    }

    /// Compute the congruence transformation `map * self * map^T` over GF(2).
    ///
    /// # Panics
    ///
    /// Panics if `map.column_count() != self.row_count()` or
    /// `self.column_count() != map.column_count()`.
    pub fn congruence(&self, map: &Self) -> Self {
        map.dot(self).mul_transpose(map)
    }
}

impl Mul<&AlignedBitView<'_>> for &AlignedBitMatrix {
    type Output = AlignedBitVec;

    fn mul(self, right: &AlignedBitView) -> Self::Output {
        assert!(right.len() >= self.column_count());
        let dots = self.rows().map(|row| row.dot(right));
        dots.collect()
    }
}

impl std::fmt::Display for AlignedBitMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.alternate() {
            write!(f, "[")?;
        }
        for row_index in 0..self.row_count() {
            for column_index in 0..self.column_count() {
                let value = i32::from(self.get((row_index, column_index)));
                write!(f, "{value:?}")?;
            }
            if f.alternate() {
                write!(f, "|")?;
            } else {
                writeln!(f)?;
            }
        }
        if f.alternate() {
            write!(f, "]")?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for AlignedBitMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AlignedBitMatrix(shape={:?},value={:#})", self.shape(), self)
    }
}

impl FromStr for AlignedBitMatrix {
    type Err = usize;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut rows = Vec::<AlignedBitVec>::new();
        let mut column_count = 0;
        for row_string in s.split(&['|', '[', ']', '(', ')', ';', '\n']) {
            if !row_string.is_empty() {
                let mut res = Vec::<bool>::new();
                for char in row_string.chars() {
                    match char {
                        '0' | '.' | '▫' | '□' => res.push(false),
                        '1' | '▪' | '■' => res.push(true),
                        ' ' | '-' | ',' => {}
                        _ => return Err(0),
                    }
                }
                if !res.is_empty() {
                    column_count = column_count.max(res.len());
                    rows.push(res.into_iter().collect());
                }
            }
        }
        Ok(AlignedBitMatrix::from_iter(rows.iter(), column_count))
    }
}

/// # Panics
///
/// Should not panic.
pub fn row_stacked<'t, Matrices>(matrices: Matrices) -> AlignedBitMatrix
where
    Matrices: IntoIterator<Item = &'t AlignedBitMatrix>,
{
    let mut buffer = Vec::<BitBlock>::new();
    let mut column_count: Option<usize> = None;
    let mut row_count = 0;
    for matrix in matrices {
        debug_assert!(column_count.is_none() || column_count.unwrap() == matrix.column_count());
        let rowstride = AlignedBitMatrix::rowstride_of(matrix.column_count());
        // Copy rows in logical order (through row pointers) rather than
        // physical block order, so that swap_rows/permute_rows are respected.
        for r in 0..matrix.row_count() {
            let row_ptr = matrix.rows[r];
            let row_blocks = unsafe { std::slice::from_raw_parts(row_ptr, rowstride) };
            buffer.extend_from_slice(row_blocks);
        }
        column_count = Some(matrix.column_count());
        row_count += matrix.row_count();
    }
    AlignedBitMatrix::from_blocks(buffer, (row_count, *column_count.get_or_insert(0)))
}

pub fn directly_summed<'t, Matrices>(matrices: Matrices) -> AlignedBitMatrix
where
    Matrices: IntoIterator<Item = &'t AlignedBitMatrix>,
{
    let mut row_count = 0;
    let mut column_count = 0;
    let vec_matrices = Vec::from_iter(matrices);
    for matrix in &vec_matrices {
        row_count += matrix.row_count();
        column_count += matrix.column_count();
    }
    let mut sum = AlignedBitMatrix::zeros(row_count, column_count);
    let mut sum_row_offset = 0;
    let mut sum_column_offset = 0;
    for matrix in &vec_matrices {
        let matrix_columns = matrix.column_count();
        for row_index in 0..matrix.row_count() {
            sum.row_mut(row_index + sum_row_offset).assign_with_offset(
                &matrix.row(row_index),
                sum_column_offset,
                matrix_columns,
            );
        }
        sum_row_offset += matrix.row_count();
        sum_column_offset += matrix_columns;
    }
    sum
}

fn pivot_of(matrix: &AlignedBitMatrix, starting_at: (usize, usize)) -> (usize, usize) {
    let (start_row, mut column_index) = starting_at;
    let row_count = matrix.row_count();
    let column_count = matrix.column_count();
    if start_row >= row_count || column_index >= column_count {
        return (start_row, column_index);
    }
    let word_bits = Word::BITS as usize;
    while column_index < column_count {
        let word_index = column_index / word_bits;
        let first_bit = column_index % word_bits;
        let mut best = (start_row, column_count);
        for row_index in start_row..row_count {
            let bits = matrix.row_words(row_index)[word_index] >> first_bit;
            let Some(offset) = bits.min_support() else { continue };
            if offset == 0 {
                return (row_index, column_index);
            }
            let column = column_index + offset;
            if column < best.1 {
                best = (row_index, column);
            }
        }
        if best.1 < column_count {
            return best;
        }
        column_index = (word_index + 1) * word_bits;
    }
    (start_row, column_count)
}

struct ReductionData {
    column_accessor: BitAccessor,
    blocks_per_row: usize,
    rowstride: usize,
    base_block: *const BitBlock,
    from_block: *mut BitBlock,
}

impl ReductionData {
    pub fn for_pivot(pivot: (usize, usize), within: &AlignedBitMatrix) -> Self {
        let start_block_offset = pivot.1 / BitBlock::BLOCK_BIT_LEN;
        let bit_index = pivot.1 % BitBlock::BLOCK_BIT_LEN;
        let from_block = unsafe { within.rows.get_unchecked(pivot.0).add(start_block_offset) };
        let base_block = unsafe { within.blocks.as_ptr().add(start_block_offset) };
        let rowstride = within.rowstride();

        ReductionData {
            column_accessor: BitAccessor::for_index::<BitBlock>(bit_index),
            blocks_per_row: rowstride - start_block_offset,
            rowstride,
            from_block,
            base_block,
        }
    }
}

fn reduce(matrix: &mut AlignedBitMatrix, from: (usize, usize)) {
    let data = ReductionData::for_pivot(from, matrix);
    let mut to_block = data.from_block;
    to_block = reduce_backward_until(data.base_block, to_block, &data);
    to_block = unsafe { to_block.add(data.rowstride * matrix.row_count()) };
    let until_block = unsafe { data.from_block.add(data.rowstride) };
    reduce_backward_until(until_block, to_block, &data);
}

fn reduce_backward_until(
    until_block: *const BitBlock,
    mut to_block: *mut BitBlock,
    data: &ReductionData,
) -> *mut BitBlock {
    while until_block != to_block {
        to_block = unsafe { to_block.sub(data.rowstride) };
        let column_value = unsafe { data.column_accessor.array_value_of(&(*to_block)) };
        if column_value {
            add_into_block(to_block, data.from_block, data.blocks_per_row);
        }
    }
    to_block
}

fn add_into_block(mut to_block: *mut BitBlock, mut from_block: *const BitBlock, block_count: usize) {
    for _ in 0..block_count {
        unsafe {
            <BitBlock as BitwisePairMut>::bitxor_assign(&mut *to_block, &*from_block);
            to_block = to_block.add(1);
            from_block = from_block.add(1);
        }
    }
}

fn reduce_with_transforms(
    matrix: &mut AlignedBitMatrix,
    transform: &mut AlignedBitMatrix,
    transform_inv_t: &mut AlignedBitMatrix,
    from: (usize, usize),
) {
    let row_count = matrix.row_count();
    for row_index in 0..from.0 {
        xor_if_column_with_transforms(from.1, matrix, transform, transform_inv_t, row_index, from.0);
    }
    for row_index in from.0 + 1..row_count {
        xor_if_column_with_transforms(from.1, matrix, transform, transform_inv_t, row_index, from.0);
    }
}

fn xor_if_column_with_transforms(
    column_index: usize,
    matrix: &mut AlignedBitMatrix,
    transform: &mut AlignedBitMatrix,
    transform_inv_t: &mut AlignedBitMatrix,
    row_index: usize,
    from_row_index: usize,
) {
    if matrix[(row_index, column_index)] {
        matrix.add_into_row(row_index, from_row_index);
        transform.add_into_row(row_index, from_row_index);
        transform_inv_t.add_into_row(from_row_index, row_index);
    }
}

pub fn kernel_basis_matrix(matrix: &AlignedBitMatrix) -> AlignedBitMatrix {
    let num_cols = matrix.column_count();
    let mut rr = matrix.clone();
    let rank_profile = rr.echelonize();
    let rank_profile_complement = complement(&rank_profile, num_cols);
    let res_row_count = num_cols - rank_profile.len();
    let mut res = AlignedBitMatrix::zeros(res_row_count, num_cols);
    for (index, elt) in rank_profile.into_iter().enumerate() {
        for (row_pos, col_src) in rank_profile_complement.iter().enumerate().take(res_row_count) {
            res.set((row_pos, elt), rr[(index, *col_src)]);
        }
    }
    for (index, position) in rank_profile_complement.into_iter().enumerate() {
        res.set((index, position), true);
    }
    res
}

#[must_use]
pub fn complete_to_full_rank_row_basis(matrix: &AlignedBitMatrix) -> Option<AlignedBitMatrix> {
    let column_count = matrix.column_count();
    let row_count = matrix.row_count();
    let mut rr = matrix.clone();
    let rank_profile = rr.echelonize();
    if rank_profile.len() != row_count {
        return None;
    }

    let mut res = AlignedBitMatrix::zeros(column_count, column_count);
    for row_index in 0..row_count {
        res.row_mut(row_index).assign(&matrix.row(row_index));
    }

    // set the remaining rows of res to the standard basis vectors corresponding to the complement of the rank profile
    let rank_profile_complement = complement(&rank_profile, column_count);
    for (index, position) in rank_profile_complement.into_iter().enumerate() {
        res.set((index + row_count, position), true);
    }

    Some(res)
}

#[must_use]
pub fn complement(v: &[usize], index_bound: usize) -> Vec<usize> {
    let values = v.iter().copied().assume_sorted_by_item();
    (0..index_bound).difference(values).collect()
}

#[cfg(test)]
mod tests {
    use super::{AlignedBitMatrix, pivot_of};
    use proptest::prelude::*;

    fn bitwise_pivot_of(matrix: &AlignedBitMatrix, starting_at: (usize, usize)) -> (usize, usize) {
        let (mut row_index, mut column_index) = starting_at;
        if row_index >= matrix.row_count() || column_index >= matrix.column_count() {
            return (row_index, column_index);
        }
        while !matrix.get((row_index, column_index)) {
            row_index += 1;
            if row_index == matrix.row_count() {
                column_index += 1;
                row_index = starting_at.0;
                if column_index == matrix.column_count() {
                    break;
                }
            }
        }
        (row_index, column_index)
    }

    fn sparse_matrix() -> impl Strategy<Value = AlignedBitMatrix> {
        (
            1usize..40,
            1usize..1100,
            prop_oneof![Just(0.5), Just(0.05), Just(0.002)],
        )
            .prop_flat_map(|(rows, columns, density)| {
                proptest::collection::vec(proptest::bool::weighted(density), rows * columns).prop_map(move |bits| {
                    let mut matrix = AlignedBitMatrix::zeros(rows, columns);
                    for (index, bit) in bits.into_iter().enumerate() {
                        if bit {
                            matrix.set((index / columns, index % columns), true);
                        }
                    }
                    matrix
                })
            })
    }

    proptest! {
        #[test]
        fn pivot_of_matches_bitwise_scan(matrix in sparse_matrix(), row_fraction in 0.0f64..1.1, column_fraction in 0.0f64..1.1) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
            let start = (
                (row_fraction * matrix.row_count() as f64) as usize,
                (column_fraction * matrix.column_count() as f64) as usize,
            );
            prop_assert_eq!(pivot_of(&matrix, start), bitwise_pivot_of(&matrix, start));
        }
    }
}
