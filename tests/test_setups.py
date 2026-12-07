import pytest

from ers.setups import SERVICE_SETUP, SETUPS, OnyxLlm, Reranker, get_setup


def test_setup_names_in_order():
    assert [setup.name for setup in SETUPS] == [
        "S1",
        "S2",
        "S2-cpu",
        "S3",
        "S4",
        "S5",
        "S6",
        "S5-local",
        "S6-local",
    ]
    assert SERVICE_SETUP == "S2"


@pytest.mark.parametrize(
    ("name", "expansion", "selection", "reranker", "llm", "calls"),
    [
        ("S1", False, None, Reranker.NONE, OnyxLlm.NONE, 0),
        ("S2", False, None, Reranker.GPU, OnyxLlm.NONE, 0),
        ("S2-cpu", False, None, Reranker.CPU, OnyxLlm.NONE, 0),
        ("S3", True, None, Reranker.NONE, OnyxLlm.HAIKU, 1),
        ("S4", False, 20, Reranker.NONE, OnyxLlm.HAIKU, 1),
        ("S5", True, 20, Reranker.NONE, OnyxLlm.HAIKU, 2),
        ("S6", True, 20, Reranker.GPU, OnyxLlm.HAIKU, 2),
        ("S5-local", True, 20, Reranker.NONE, OnyxLlm.LOCAL, 2),
        ("S6-local", True, 20, Reranker.GPU, OnyxLlm.LOCAL, 2),
    ],
)
def test_switches_and_llm_calls_match_spec(name, expansion, selection, reranker, llm, calls):
    setup = get_setup(name)
    assert setup.run_query_expansion is expansion
    assert setup.llm_selection_docs == selection
    assert setup.reranker is reranker
    assert setup.onyx_llm is llm
    assert setup.onyx_llm_calls == calls


def test_answer_runs_and_warmups():
    for setup in SETUPS:
        if setup.name == "S2-cpu":
            assert (setup.answer_run, setup.warmup, setup.runs) == (False, 2, 1)
        else:
            assert (setup.answer_run, setup.warmup, setup.runs) == (True, 20, 3)


def test_unknown_setup_error_lists_choices():
    with pytest.raises(KeyError, match="S6-local"):
        get_setup("S9")
