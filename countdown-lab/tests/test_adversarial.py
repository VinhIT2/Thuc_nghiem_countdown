import copy
import pytest
from src.verifier import verify
from src.reward import score
from src.baseline import select


class TestVerifierAdversarial:
    def test_fraction_becomes_integer_via_extra_operations(self):
        numbers, target = [2, 3, 4, 6], 4
        r = verify("FINAL: (6/3)/(2/4)", numbers, target)
        assert r["valid"] and r["target_ok"]

    def test_uses_constants_not_in_numbers(self):
        numbers, target = [2, 3, 7, 10], 22
        r = verify("FINAL: 10/1+3+7+2", numbers, target)
        assert r["error_code"] == "NUMBERS"

    def test_reuses_number_after_canceling(self):
        numbers, target = [2, 3, 7, 10], 22
        r = verify("FINAL: 10+3+7+2+2-2", numbers, target)
        assert r["error_code"] == "NUMBERS"

    def test_negative_intermediate_still_valid(self):
        numbers, target = [2, 3, 7, 10], 16
        r = verify("FINAL: -3+10+7+2", numbers, target)
        assert r["valid"] and r["target_ok"]

    def test_unicode_minus_rejected(self):
        numbers, target = [2, 3, 7, 10], 47
        r = verify("FINAL: (10\u22123)*7-2", numbers, target)
        assert r["error_code"] == "TOKEN"

    def test_case_variants_of_final_marker_rejected(self):
        numbers, target = [2, 3, 7, 10], 47
        for text in [
            "final: (10-3)*7-2",
            "FINAL (10-3)*7-2",
        ]:
            r = verify(text, numbers, target)
            assert not r["valid"]
            assert r["error_code"] in {"MARKER", "MARKER_COUNT"}
        # Bieu thuc duoc phep bat dau sau newline vi parser strip khoang trang
        r = verify("FINAL:\n(10-3)*7-2", numbers, target)
        assert r["valid"] and r["target_ok"]

    def test_trailing_reasoning_after_final_line_rejected(self):
        numbers, target = [2, 3, 7, 10], 22
        r = verify("FINAL: 10+3+7+2\nThanks", numbers, target)
        assert r["error_code"] == "FINAL_LINE"

    def test_exponential_notation_rejected(self):
        numbers, target = [2, 3, 7, 10], 22
        r = verify("FINAL: 1e1+3+7+2", numbers, target)
        assert r["error_code"] == "TOKEN"

    def test_bool_literal_rejected(self):
        numbers, target = [1, 2, 3, 7], 13
        r = verify("FINAL: True+3+7+2", numbers, target)
        assert r["error_code"] == "TOKEN"

    def test_hex_literal_rejected(self):
        numbers, target = [2, 3, 7, 10], 22
        r = verify("FINAL: 0xA+3+7+2", numbers, target)
        assert r["error_code"] == "TOKEN"

    def test_float_literal_rejected(self):
        numbers, target = [2, 3, 7, 10], 22
        r = verify("FINAL: 10.0+3+7+2", numbers, target)
        assert r["error_code"] == "TOKEN"

    def test_empty_final_expression(self):
        numbers, target = [2, 3, 7, 10], 47
        r = verify("FINAL: ", numbers, target)
        assert not r["valid"]

    def test_large_literal_rejected(self):
        numbers, target = [2, 3, 7, 10], 22
        r = verify("FINAL: 1000000+3+7+2", numbers, target)
        assert r["error_code"] == "LITERAL_LIMIT"

    def test_output_limit_rejected(self):
        numbers, target = [2, 3, 7, 10], 47
        r = verify("FINAL: " + "1" * 9000, numbers, target)
        assert r["error_code"] == "OUTPUT_LIMIT"


class TestRewardAdversarial:
    def test_binary_only_full_credit(self):
        ok = verify("FINAL: (10-3)*7-2", [2, 3, 7, 10], 47)
        wrong = verify("FINAL: 2+3+7+10", [2, 3, 7, 10], 47)
        invalid = verify("FINAL: 2+3+7", [2, 3, 7, 10], 47)
        assert score(ok) == 1.0
        assert score(wrong) == 0.0
        assert score(invalid) == 0.0

    def test_shaped_partial_credit(self):
        ok = verify("FINAL: (10-3)*7-2", [2, 3, 7, 10], 47)
        wrong = verify("FINAL: 2+3+7+10", [2, 3, 7, 10], 47)
        invalid = verify("FINAL: 2+3+7", [2, 3, 7, 10], 47)
        assert score(ok, "shaped") == 1.0
        assert score(wrong, "shaped") == 0.1
        assert score(invalid, "shaped") == 0.0

    def test_shaped_can_exceed_binary_on_valid_wrong(self):
        wrong = verify("FINAL: 2+3+7+10", [2, 3, 7, 10], 47)
        assert score(wrong, "shaped") > score(wrong)


class TestSelectAdversarial:
    def make_log(self, output, target_ok, value="47", sample_index=0, method="POOL"):
        return {
            "problem_id": "p1",
            "split": "test-id",
            "sample_index": sample_index,
            "seed": sample_index,
            "output": output,
            "verifier": {"valid": True, "target_ok": target_ok, "value": value, "error_code": None},
            "tokens": 10,
            "seconds": 0.1,
            "method": method,
            "config_id": "t",
            "prompt_hash": "x",
        }

    def test_b2_tie_breaks_consistently(self):
        logs = [
            self.make_log("FINAL: 2+3+7+10", False, "22", 0),
            self.make_log("FINAL: 2+3+7+10", False, "22", 1),
            self.make_log("FINAL: 1+3+7+10", False, "21", 2),
        ]
        chosen = select(logs, "B2")
        assert chosen["output"] == "FINAL: 2+3+7+10"

    def test_b2_no_valid_chooses_majority_invalid(self):
        logs = [
            self.make_log("FINAL: 2+3+7+10", False, "22", 0),
            self.make_log("FINAL: 2+3+7+10", False, "22", 1),
            self.make_log("FINAL: 1+2+3+4", False, "10", 2),
        ]
        chosen = select(logs, "B2")
        assert chosen["output"] == "FINAL: 2+3+7+10"
        assert not chosen["verifier"]["target_ok"]

    def test_b3_prefers_valid_and_correct(self):
        logs = [
            self.make_log("FINAL: 2+3+7+10", False, "22", 0),
            self.make_log("FINAL: (10-3)*7-2", True, "47", 1),
            self.make_log("FINAL: 1+2+3+4", False, "10", 2),
        ]
        chosen = select(logs, "B3")
        assert chosen["verifier"]["target_ok"]
        assert chosen["output"] == "FINAL: (10-3)*7-2"

    def test_b3_all_invalid_picks_first_valid(self):
        logs = [
            self.make_log("FINAL: 2+3+7+10", False, "22", 0),
            self.make_log("FINAL: 1+2+3+4", False, "10", 1),
        ]
        chosen = select(logs, "B3")
        assert not chosen["verifier"]["target_ok"]

    def test_b3_empty_pool_raises(self):
        with pytest.raises(IndexError):
            select([], "B3")

    def test_unknown_style_raises(self):
        logs = [self.make_log("FINAL: 2+3+7+10", False, "22", 0)]
        with pytest.raises(ValueError):
            select(logs, "B9")
