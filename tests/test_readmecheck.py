from ers.cli import main
from ers.readmecheck import readme_mismatches, results_rows

HEADER = "| Setup | Score |\n|---|---:|"
EXPECTED = "| Hybrid search | 0.801 |"
README = f"# Enterprise RAG\n\n## Results\n\n{HEADER}\n{EXPECTED}\n"


def test_matching_rows():
    assert readme_mismatches(README, [f"{HEADER}\n{EXPECTED}\n"]) == []


def test_edited_number_is_reported():
    edited = "| Hybrid search | 0.810 |"
    assert readme_mismatches(README.replace(EXPECTED, edited), [EXPECTED]) == [edited]


def test_result_rows_exclude_other_sections():
    extra = f"\n## Trade-offs\n\n{HEADER}\n| Example | 0.999 |\n"
    assert results_rows(README + extra) == [EXPECTED]


def test_separate_result_tables_both_contribute_rows():
    second = "| GPU reranking | 0.852 |"
    assert results_rows(f"{README}\nThe reranked setup.\n\n{HEADER}\n{second}\n") == [
        EXPECTED,
        second,
    ]


def test_cli_rejects_a_readme_without_result_rows(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text(f"# Enterprise RAG\n\n## Results\n\n{HEADER}\n", encoding="utf-8")
    results = tmp_path / "benchmark.md"
    results.write_text(EXPECTED, encoding="utf-8")

    code = main(["check-readme", "--readme", str(readme), "--results", str(results)])

    assert code == 1
    assert "no results rows" in capsys.readouterr().err.casefold()


def test_cli_reports_matching_results(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    results = tmp_path / "benchmark.md"
    results.write_text(EXPECTED, encoding="utf-8")

    code = main(["check-readme", "--readme", str(readme), "--results", str(results)])

    assert code == 0
    assert "README matches results" in capsys.readouterr().out


def test_cli_reports_an_edited_row_without_optional_outer_pipes(tmp_path, capsys):
    edited = "Hybrid + GPU reranker | 0.859"
    readme = tmp_path / "README.md"
    readme.write_text(f"{README}{edited}\n", encoding="utf-8")
    results = tmp_path / "benchmark.md"
    results.write_text(f"{EXPECTED}\n| Hybrid + GPU reranker | 0.852 |\n", encoding="utf-8")

    code = main(["check-readme", "--readme", str(readme), "--results", str(results)])

    assert code == 1
    assert capsys.readouterr().out.strip() == edited
