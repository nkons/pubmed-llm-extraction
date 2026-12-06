"""Best-effort country of an author affiliation, e.g. "..., Chengdu, China." -> "China".

PubMed affiliations are free text that usually ends with the country, sometimes followed by an
e-mail address. Only names found in the country list below are accepted, so a trailing
"Department of Infectious Diseases" yields None rather than a wrong country.
"""

import re

_COUNTRIES = """
Afghanistan|Albania|Algeria|Andorra|Angola|Argentina|Armenia|Australia|Austria|Azerbaijan|
Bahamas|Bahrain|Bangladesh|Barbados|Belarus|Belgium|Belize|Benin|Bhutan|Bolivia|
Bosnia and Herzegovina|Botswana|Brazil|Brunei|Bulgaria|Burkina Faso|Burundi|Cambodia|Cameroon|
Canada|Chad|Chile|China|Colombia|Congo|Costa Rica|Croatia|Cuba|Cyprus|Czech Republic|Denmark|
Djibouti|Dominican Republic|Ecuador|Egypt|El Salvador|Eritrea|Estonia|Eswatini|Ethiopia|Fiji|
Finland|France|Gabon|Gambia|Georgia|Germany|Ghana|Greece|Guatemala|Guinea|Haiti|Honduras|
Hong Kong|Hungary|Iceland|India|Indonesia|Iran|Iraq|Ireland|Israel|Italy|Ivory Coast|Jamaica|
Japan|Jordan|Kazakhstan|Kenya|Kosovo|Kuwait|Kyrgyzstan|Laos|Latvia|Lebanon|Lesotho|Liberia|
Libya|Lithuania|Luxembourg|Macau|Madagascar|Malawi|Malaysia|Maldives|Mali|Malta|Mauritania|
Mauritius|Mexico|Moldova|Monaco|Mongolia|Montenegro|Morocco|Mozambique|Myanmar|Namibia|Nepal|
Netherlands|New Zealand|Nicaragua|Niger|Nigeria|North Macedonia|Norway|Oman|Pakistan|Palestine|
Panama|Papua New Guinea|Paraguay|Peru|Philippines|Poland|Portugal|Qatar|Romania|Russia|Rwanda|
Saudi Arabia|Senegal|Serbia|Sierra Leone|Singapore|Slovakia|Slovenia|Somalia|South Africa|
South Korea|South Sudan|Spain|Sri Lanka|Sudan|Suriname|Sweden|Switzerland|Syria|Taiwan|
Tajikistan|Tanzania|Thailand|Togo|Trinidad and Tobago|Tunisia|Turkey|Turkmenistan|Uganda|
Ukraine|United Arab Emirates|United Kingdom|United States|Uruguay|Uzbekistan|Venezuela|Vietnam|
Yemen|Zambia|Zimbabwe
"""

COUNTRY_ALIASES = {
    "usa": "United States",
    "u.s.a": "United States",
    "us": "United States",
    "united states of america": "United States",
    "uk": "United Kingdom",
    "england": "United Kingdom",
    "scotland": "United Kingdom",
    "wales": "United Kingdom",
    "northern ireland": "United Kingdom",
    "great britain": "United Kingdom",
    "p.r. china": "China",
    "pr china": "China",
    "p. r. china": "China",
    "people's republic of china": "China",
    "roc": "Taiwan",
    "republic of china": "Taiwan",
    "korea": "South Korea",
    "republic of korea": "South Korea",
    "korea, republic of": "South Korea",
    "brasil": "Brazil",
    "the netherlands": "Netherlands",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
    "viet nam": "Vietnam",
    "russian federation": "Russia",
    "iran (islamic republic of)": "Iran",
    "côte d'ivoire": "Ivory Coast",
    "czechia": "Czech Republic",
    "uae": "United Arab Emirates",
}

_KNOWN = {name.casefold(): name for name in re.split(r"\|\s*", _COUNTRIES.strip())}
_KNOWN.update(COUNTRY_ALIASES)

_EMAIL_TAIL = re.compile(r"(?:electronic address|e-?mail)\s*:.*$", re.IGNORECASE)
_EMAIL = re.compile(r"\S+@\S+")
_POSTCODE = re.compile(r"[\s-]*\d[\d\s-]*$")


def country_from_affiliation(affiliation: str | None) -> str | None:
    """Return the country named at the end of an affiliation, or None if none is recognised."""
    if not affiliation:
        return None
    text = _EMAIL.sub("", _EMAIL_TAIL.sub("", affiliation))
    # Segments are separated by commas/semicolons, sometimes by ". " (e.g. "Oeiras. Portugal").
    segments = [s.strip(" .") for s in re.split(r"[,;]|\.\s+", text) if s.strip(" .")]
    for segment in reversed(segments[-2:]):  # the country is (nearly) always at the end
        country = _KNOWN.get(_POSTCODE.sub("", segment).strip(" .").casefold())
        if country:
            return country
    return None
