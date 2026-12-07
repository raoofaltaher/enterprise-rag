from ers.cli import parse_args


def test_cli_has_stack_commands():
    setup = parse_args(["setup", "--profile", "gpu", "--local-llm"])
    assert setup.profile == ["gpu"]
    assert setup.local_llm is True
    corpus = parse_args(["corpus"])
    assert corpus.size == 3000
    assert corpus.seed == 20261203
    assert parse_args(["load"]).concurrency == 4
    assert parse_args(["onyx-search", "a question"]).query == "a question"
