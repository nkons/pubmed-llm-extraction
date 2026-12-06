import pytest

from pubmed_llm_extraction.geography import country_from_affiliation


@pytest.mark.parametrize(
    ("affiliation", "country"),
    [
        ("West China Hospital, Sichuan University, Chengdu, China.", "China"),
        ("Children's Hospital of Philadelphia, PA, USA. flanneryd@chop.edu", "United States"),
        ("JMI Laboratories, Iowa, USA. Electronic address: x@jmilabs.com", "United States"),
        ("Department of Medicine, Seoul, Republic of Korea", "South Korea"),
        ("National University Hospital, Singapore 117545", "Singapore"),
        ("Instituto de Tecnologia. Universidade Nova de Lisboa. Oeiras. Portugal", "Portugal"),
        ("Kyiv Medical University, Kyiv, UKRAINE", "Ukraine"),
        ("Taipei Veterans General Hospital, Taipei, Taiwan, ROC", "Taiwan"),
        ("Hospital X, Sao Paulo, Brasil", "Brazil"),
        ("Tosei General Hospital", None),  # no country named
        ("Department of Infectious Diseases", None),
        ("", None),
        (None, None),
    ],
)  # fmt: skip
def test_country_from_affiliation(affiliation, country):
    assert country_from_affiliation(affiliation) == country
