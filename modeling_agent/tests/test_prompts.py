from __future__ import annotations

import re
import unittest
from pathlib import Path

import modeling_env
from prompts import CHILD_OVERLAY, SYSTEM_PROMPT

GUIDE = (Path(__file__).resolve().parents[1] / "guides" / "modeling-guide.md").read_text()


class SystemPromptTests(unittest.TestCase):
    """The prompt sets the role and the rules; the guide carries the procedure and the expert notes."""

    def test_keeps_the_rules(self):
        for text in ("Never mirror an atomic model", "flip the map", "Submit one only when the user wants a model",
                     "not a source of coordinates", "at most 4 processors", "Never overwrite an input"):
            self.assertIn(text, SYSTEM_PROMPT)

    def test_points_to_the_guide_and_the_sub_agents(self):
        for text in ("guide_search(term)", "guide_section(name)", "standard pipeline", "`rlm(task)`",
                     "final_summary.json", "decision_log.md", "final_model.cif"):
            self.assertIn(text, SYSTEM_PROMPT)

    def test_lists_each_function_once_with_its_signature(self):
        listing = modeling_env.functions_prompt()
        self.assertIn(listing, SYSTEM_PROMPT)
        self.assertIn("`trim_regions(model_path, output_path, regions, reason='')`", listing)
        self.assertIn("`edit_model(model_path, output_path, operations)`", listing)
        for line in listing.splitlines():
            if line:
                self.assertRegex(line, r"^- `\w+\(.*\)`: \S")
                self.assertLess(len(line), 260, line)

    def test_child_overlay_keeps_the_sub_agent_to_its_task(self):
        for text in ("sub-agent", "only the task", "name your outputs distinctly", "CryoZeta",
                     "Do not ask the user"):
            self.assertIn(text, CHILD_OVERLAY)
        self.assertNotIn(CHILD_OVERLAY[:60], SYSTEM_PROMPT)


class GuideTests(unittest.TestCase):
    def test_part_two_carries_the_expert_guidance(self):
        for text in ("Map and contour", "Map hand", "Candidates", "Assembly sanity checks", "What to remove",
                     "Refinement", "Judging a model", "unscored does not mean supported", "cleavage sites",
                     "Expression tags", "go back to the", "phenix.dock_in_map", "phenix.fit_loops",
                     "phenix.mtriage", "chimerax --nogui", "ROSETTA3_DB", "no OpenGL", "independent modeling attempt",
                     "complete biological assembly", "never copy their coordinates"):
            self.assertIn(text, GUIDE)

    def test_part_one_names_the_function_of_each_stage(self):
        stages = re.split(r"^## Stage \d+: .+$", GUIDE.split("# Part 2")[0], flags=re.MULTILINE)[1:]
        expected = ["map_info", "search_pdb_homologs", "render_map_views", "flip_map", "submit_cryozeta",
                    "run_daq", "compare_map_hands", "trim_regions", "refine_rosetta", "validate_model_phenix"]
        self.assertEqual(len(stages), 10)
        for text, name in zip(stages, expected):
            self.assertIn(name, text)

    def test_lists_the_final_summary_keys(self):
        for key in ("final_model", "map_used", "map_hand", "contour", "resolution", "cryozeta_jobs",
                    "starting_candidate", "edits", "refinement", "final_metrics", "limitations"):
            self.assertIn(f"`{key}`", GUIDE)

    def test_names_only_functions_that_exist(self):
        import tools

        names = {name for _, group in tools.FUNCTION_GROUPS for name in group}
        names |= {"tools", "help", "guide_search", "guide_section", "rlm"}
        called = set(re.findall(r"`([a-z_]+)\(", GUIDE))
        self.assertEqual(called - names, set())

    def test_trimming_is_a_decision_not_a_threshold(self):
        stage = re.search(r"## Stage 8:.*?(?=^## )", GUIDE, re.MULTILINE | re.DOTALL).group(0)
        self.assertIn("not a threshold", stage)
        self.assertEqual(GUIDE.count("-0.5. Use"), 1)


if __name__ == "__main__":
    unittest.main()
