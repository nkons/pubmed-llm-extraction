from pubmed_llm_extraction.analysis import Analysis, key_findings
from pubmed_llm_extraction.config import DEFAULT_SEARCH_URL
from pubmed_llm_extraction.storage import write_outputs
from tests.conftest import sample_results


def analysis_of(tmp_path, results=None, metadata=None) -> Analysis:
    write_outputs(results or sample_results(), tmp_path, metadata or {})
    return Analysis.from_output_dir(tmp_path)


def test_counts_are_papers_and_skip_ungrounded_entities(tmp_path):
    analysis = analysis_of(tmp_path)

    assert analysis.n_analysed == 3
    diseases = analysis.ranking("disease").set_index("name")
    assert diseases.loc["pneumonia", "papers"] == 3
    assert "meningitis" not in diseases.index  # not grounded in the abstract


def test_rankings_leave_out_drug_classes_but_class_chart_keeps_them(tmp_path):
    analysis = analysis_of(tmp_path)

    assert "carbapenem" not in set(analysis.ranking("treatment")["name"])
    assert "carbapenem" not in set(analysis.treatment_table()["name"])
    classes = analysis.category_ranking("treatment").set_index("category")["papers"]
    assert classes["carbapenem"] == 3


def test_treatment_table_splits_therapy_and_susceptibility(tmp_path):
    table = analysis_of(tmp_path).treatment_table().set_index("name")
    assert table.loc["amikacin", ["therapy", "susceptibility_only"]].tolist() == [0, 3]
    assert table.loc["colistin", ["therapy", "susceptibility_only"]].tolist() == [3, 0]


def test_drug_groups(tmp_path):
    groups = analysis_of(tmp_path).drug_group_table().set_index("group")
    newer = groups.loc["Newer beta-lactam combinations and cefiderocol"]
    assert (newer["therapy"], newer["susceptibility_only"], newer["therapy_share"]) == (3, 0, 1.0)
    carbapenems = groups.loc["Carbapenems"]  # only the class, only in susceptibility results
    assert (carbapenems["therapy"], carbapenems["susceptibility_only"]) == (0, 3)
    assert groups.loc["Tetracyclines (incl. tigecycline)", "total"] == 0


def test_countries_and_cooccurrence(tmp_path):
    analysis = analysis_of(tmp_path)

    countries = analysis.country_ranking().set_index("country")["papers"]
    assert countries.to_dict() == {"China": 2, "Brazil": 1}
    matrix = analysis.cooccurrence(
        "pathogen", ["Klebsiella pneumoniae"], "resistance_gene", ["KPC", "NDM"]
    )
    assert matrix.iloc[0].tolist() == [3, 0]
    assert analysis.top_host("KPC") == ("Klebsiella pneumoniae", 3)


def test_key_findings_are_data_driven(tmp_path):
    text = " ".join(key_findings(analysis_of(tmp_path)))

    assert "3 papers analysed, from 2 countries" in text
    assert "China leads with 2" in text
    assert "Klebsiella pneumoniae is the most studied pathogen (3, 100%)." in text
    assert "KPC (3; with Klebsiella pneumoniae in 3)" in text
    assert "carbapenems 0% (0 of 3)" in text
    assert "followed by ." not in text


def test_key_findings_with_a_single_paper_read_naturally(tmp_path):
    findings = key_findings(analysis_of(tmp_path, sample_results(1)))
    assert findings[0].startswith("1 paper analysed, from 1 country")
    assert all("followed by ." not in f and "followed by ," not in f for f in findings)


def test_search_window_note_explains_issue_dates(tmp_path):
    note = analysis_of(tmp_path, metadata={"search_url": DEFAULT_SEARCH_URL}).search_window_note()
    assert "2022/1/1-2022/1/30" in note
    assert "online-first" in note
    assert "not trends over time" in note
