from pathlib import Path
import unittest

import mutants


class MutantSelectionTests(unittest.TestCase):
    def test_python_projects_are_selected_by_changed_source_path(self):
        self.assertEqual(
            mutants.python_projects(
                "python",
                {
                    "deq/deq/decoder.py",
                    "deq/tests/test_decoder.py",
                    "deq/deqagram/bindings/python/deqagram/_nodes.py",
                },
            ),
            [
                ("deq", mutants.ROOT / "deq"),
                ("deqagram", mutants.ROOT / "deq/deqagram/bindings/python"),
            ],
        )

    def test_qodec_python_only_selects_package_source(self):
        self.assertEqual(
            mutants.python_projects(
                "qodec-python",
                {
                    "qodec/bindings/python/python/qodec/_nodes.py",
                    "qodec/bindings/python/tests/test_nodes.py",
                },
            ),
            [("qodec", mutants.ROOT / "qodec/bindings/python")],
        )

    def test_python_mutations_run_all_tests_and_require_full_score(self):
        command = mutants.python_command("origin/main")
        self.assertIn("--selection", command)
        self.assertIn("all", command)
        self.assertEqual(command[command.index("--min-score") + 1], "100")

    def test_non_source_changes_do_not_schedule_mutation_runs(self):
        self.assertEqual(mutants.python_projects("python", {"deq/README.md"}), [])


class RustMutantLimitTests(unittest.TestCase):
    def test_sample_is_capped_unique_and_reproducible(self):
        selected = mutants.select_mutants(100, 40)
        self.assertEqual(len(selected), 40)
        self.assertEqual(len(set(selected)), 40)
        self.assertTrue(all(0 <= index < 100 for index in selected))
        self.assertEqual(selected, mutants.select_mutants(100, 40))

    def test_small_diffs_test_every_mutant(self):
        self.assertEqual(sorted(mutants.select_mutants(5, 40)), [0, 1, 2, 3, 4])

    def test_each_run_tests_one_mutant_without_a_baseline(self):
        command = mutants.rust_command(3, 45, Path("changes.diff"), Path("out"))
        self.assertEqual(command[command.index("--shard") + 1], "3/45")
        self.assertEqual(command[command.index("--sharding") + 1], "round-robin")
        self.assertEqual(command[command.index("--baseline") + 1], "skip")
        self.assertIn("--in-place", command)

    def test_no_mutant_starts_after_the_budget(self):
        now = [0.0]

        def run_one(index):
            now[0] += 60
            return 0

        results = mutants.run_within_budget([7, 8, 9, 10], run_one, 150, clock=lambda: now[0])
        self.assertEqual(results, [(7, 0), (8, 0), (9, 0)])


if __name__ == "__main__":
    unittest.main()
