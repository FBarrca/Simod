import pytest

from simod.search import STATUS_FAIL, STATUS_OK, search


def test_exhaustive_search_keeps_winning_artifacts_and_skips_duplicates():
    def evaluate(params):
        return {"status": STATUS_OK, "loss": int(params["batching"]), "output_dir": str(params["batching"])}

    trials, best = search({"batching": [True, False, True], "granularity": (60, 60)}, evaluate, 10)
    assert len(trials) == 2
    assert best["params"] == {"granularity": 60, "batching": False}
    assert best["output_dir"] == "False"


@pytest.mark.parametrize("budget", [1, 7, 19])
def test_continuous_search_honors_budget_and_domains(budget):
    def evaluate(params):
        assert 0.1 <= params["confidence"] <= 0.9
        assert params["method"] in {"pool", "resource"}
        return {"status": STATUS_OK, "loss": abs(0.4 - params["confidence"])}

    trials, best = search({"confidence": (0.1, 0.9), "method": ["pool", "resource"]}, evaluate, budget, rng=17)
    assert len(trials) == budget
    assert best["loss"] == min(row["loss"] for row in trials)


def test_failed_and_nonfinite_trials_cannot_win():
    def evaluate(params):
        return [
            {"status": STATUS_FAIL, "loss": 0},
            {"status": STATUS_OK, "loss": float("nan")},
            {"status": STATUS_OK, "loss": 2},
        ][params["candidate"]]

    _, best = search({"candidate": [0, 1, 2]}, evaluate, 3)
    assert best["params"] == {"candidate": 2}
    with pytest.raises(RuntimeError, match="All mining candidates failed"):
        search({"candidate": [0, 1]}, evaluate, 2)
