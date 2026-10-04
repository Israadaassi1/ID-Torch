"""AI Debugger code_refs (FR-9.1): pointing the user at the specific source
line worth looking at, given the rule-based error classification. Pure — no
DB, no subprocess. Kept separate from test_debugger.py, whose other tests
drive a real DB pipeline."""

from studio_api.training.debugger import find_code_refs


class TestFindCodeRefs:
    def test_shape_mismatch_finds_linear_and_conv_layers_with_line_numbers(self) -> None:
        code = (
            "import torch.nn as nn\n\n"
            "class Model(nn.Module):\n"
            "    def __init__(self):\n"
            "        self.fc = nn.Linear(784, 10)\n"
        )
        refs = find_code_refs("shape_mismatch", {"model.py": code})
        assert refs == [
            {
                "file": "model.py",
                "line": 5,
                "note": "A Linear layer's in_features must match the incoming "
                "tensor's last dimension.",
            }
        ]

    def test_an_error_class_with_no_natural_code_location_is_empty(self) -> None:
        assert find_code_refs("cuda_oom", {"model.py": "nn.Linear(784, 10)"}) == []
        assert find_code_refs("dependency_conflict", {"model.py": "nn.Linear(784, 10)"}) == []
        assert find_code_refs("config_error", {"model.py": "nn.Linear(784, 10)"}) == []

    def test_an_unrecognized_class_is_empty(self) -> None:
        assert find_code_refs("unknown_error", {"model.py": "nn.Linear(784, 10)"}) == []

    def test_no_files_is_empty(self) -> None:
        assert find_code_refs("shape_mismatch", {}) == []

    def test_no_matching_line_is_empty(self) -> None:
        assert find_code_refs("gradient_explosion", {"model.py": "x = 1\ny = 2\n"}) == []

    def test_scans_every_file_in_sorted_order(self) -> None:
        files = {
            "b_head.py": "self.head = nn.Linear(64, 2)\n",
            "a_backbone.py": "self.stem = nn.Conv2d(3, 16, 3)\n",
        }
        refs = find_code_refs("shape_mismatch", files, limit=10)
        assert [r["file"] for r in refs] == ["a_backbone.py", "b_head.py"]

    def test_respects_the_limit_across_files(self) -> None:
        files = {
            "model.py": "\n".join(f"self.l{i} = nn.Linear(8, 8)" for i in range(10)),
        }
        refs = find_code_refs("shape_mismatch", files, limit=3)
        assert len(refs) == 3
        assert [r["line"] for r in refs] == [1, 2, 3]

    def test_multiple_patterns_in_the_same_class_both_match(self) -> None:
        code = "self.fc = nn.Linear(8, 8)\nself.conv = nn.Conv2d(3, 8, 3)\n"
        refs = find_code_refs("shape_mismatch", {"model.py": code}, limit=10)
        assert len(refs) == 2
        assert refs[0]["line"] == 1
        assert refs[1]["line"] == 2
        assert "Linear" in refs[0]["note"]
        assert "Conv" in refs[1]["note"]

    def test_dataloader_crash_finds_getitem_and_dataloader_construction(self) -> None:
        code = "def __getitem__(self, idx):\n    pass\n\nDataLoader(ds, num_workers=4)\n"
        refs = find_code_refs("dataloader_crash", {"model.py": code}, limit=10)
        assert [r["line"] for r in refs] == [1, 4]

    def test_gradient_explosion_finds_the_optimizer_construction(self) -> None:
        code = "opt = torch.optim.Adam(params, lr=0.1)\n"
        refs = find_code_refs("gradient_explosion", {"model.py": code})
        assert refs[0]["line"] == 1
        assert "learning rate" in refs[0]["note"]
