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


if __name__ == "__main__":
    unittest.main()
