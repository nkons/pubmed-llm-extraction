"""Build `visual_analysis.xlsx` - native, editable Excel charts - from the CSV outputs.

This module only renders; the numbers come from `analysis.py`. It reads only papers.csv and
entities.csv, so it can be re-run (`pubmed-llm-extraction visualize`) without scraping or
calling the LLM.

Styling: one blue for single-series bars, blue/orange for two-series stacked bars (a colour pair
validated for colour-vision deficiency), and a one-hue blue ramp for the co-occurrence heatmaps
(Excel has no heatmap chart type, so they are colour-scaled matrices). Every chart sits next to the
table it is drawn from, and every sheet prints/exports landscape on one page.
"""

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import xlsxwriter
from xlsxwriter.chart import Chart
from xlsxwriter.workbook import Workbook
from xlsxwriter.worksheet import Worksheet

from pubmed_llm_extraction.analysis import Analysis, key_findings
from pubmed_llm_extraction.fileio import atomic_output
from pubmed_llm_extraction.storage import load_entities

WORKBOOK_NAME = "visual_analysis.xlsx"
TOP_N = 15
MATRIX_ROWS = 10
MATRIX_COLS = 10

# Palette: categorical slots 1-2, chrome and ink tones.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
HEAT_LOW = "#fcfcfb"
HEAT_HIGH = "#1c5cab"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
HEADER_FILL = "#f0efec"

CHART_SIZE = {"width": 760, "height": 470}
CHART_ROWS = 25  # rows covered by one chart at the default row height


# --------------------------------------------------------------------------------------------
# Specs: what a table-and-chart section shows
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Col:
    header: str
    field: str
    kind: str = "text"  # text | int | pct
    width: int = 12


@dataclass(frozen=True)
class Series:
    label: str
    field: str
    color: str = BLUE


@dataclass
class Section:
    """A table at the left and a horizontal bar chart of some of its columns at the right."""

    frame: pd.DataFrame
    columns: list[Col]
    chart_title: str
    series: list[Series]
    heading: str | None = None
    stacked: bool = False


class _Formats:
    def __init__(self, wb: Workbook):
        add = wb.add_format
        self.title = add({"bold": True, "font_size": 16, "font_color": INK})
        self.subtitle = add({"font_color": INK_SECONDARY})
        self.section = add({"bold": True, "font_size": 12, "font_color": INK})
        self.header = add(
            {
                "bold": True,
                "bg_color": HEADER_FILL,
                "font_color": INK,
                "bottom": 1,
                "bottom_color": AXIS,
                "valign": "bottom",
                "text_wrap": True,
            }
        )
        self.header_plain = add(
            {"bold": True, "font_color": INK, "valign": "bottom", "bottom": 1, "bottom_color": AXIS}
        )
        self.header_rotated = add(
            {
                "bold": True,
                "font_color": INK,
                "rotation": 90,
                "align": "center",
                "valign": "bottom",
                "bottom": 1,
                "bottom_color": AXIS,
            }
        )
        self.text = add({"font_color": INK, "valign": "top"})
        self.wrap = add({"font_color": INK, "text_wrap": True, "valign": "top"})
        self.int = add({"num_format": "0", "font_color": INK})
        self.pct = add({"num_format": "0%", "font_color": INK})
        self.note = add({"italic": True, "font_color": INK_MUTED, "text_wrap": True})
        self.kpi_value = add({"font_size": 22, "bold": True, "font_color": INK, "align": "left"})
        self.kpi_label = add({"font_color": INK_SECONDARY, "text_wrap": True, "valign": "top"})
        self.heat = add({"num_format": "0;-0;;@", "align": "center", "font_color": INK})
        self.heat_strong = add({"font_color": "#ffffff", "bold": True})

    def for_kind(self, kind: str):
        return {"int": self.int, "pct": self.pct}.get(kind, self.text)


# --------------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------------


def _add_sheet(wb: Workbook, name: str, *, one_page: bool = True) -> Worksheet:
    """New worksheet that prints/exports landscape, one page wide (and tall, for chart sheets)."""
    ws = wb.add_worksheet(name)
    ws.set_landscape()
    ws.fit_to_pages(1, 1 if one_page else 0)
    if one_page:
        ws.hide_gridlines(2)  # analysis sheets read like a report page
    return ws


def _bar_chart(
    wb: Workbook,
    sheet: str,
    first_row: int,
    last_row: int,
    category_col: int,
    series: list[tuple[str, int, str]],  # (label, value column, colour)
    title: str,
    max_value: float,
    *,
    stacked: bool = False,
) -> Chart:
    """Horizontal bar chart with recessive chrome: largest bar on top, hairline grid."""
    chart = wb.add_chart({"type": "bar", "subtype": "stacked"} if stacked else {"type": "bar"})
    for label, value_col, color in series:
        chart.add_series(
            {
                "name": label,
                "categories": [sheet, first_row, category_col, last_row, category_col],
                "values": [sheet, first_row, value_col, last_row, value_col],
                "fill": {"color": color},
                # In stacks a thin white outline reads as a gap between the segments.
                "border": {"color": "#ffffff", "width": 1.25} if stacked else {"none": True},
                "gap": 70,
            }
        )
    step = next(
        (u for limit, u in ((8, 1), (16, 2), (40, 5), (80, 10)) if max_value <= limit), None
    )
    value_axis = {
        "name": "Papers",
        "name_font": {"size": 9, "bold": False, "color": INK_SECONDARY},
        "num_font": {"size": 9, "color": INK_SECONDARY},
        "num_format": "0",
        "min": 0,
        "major_gridlines": {"visible": True, "line": {"color": GRID, "width": 0.75}},
        "line": {"none": True},
    }
    if step:
        value_axis["major_unit"] = step
    chart.set_title({"name": title, "name_font": {"size": 12, "bold": True, "color": INK}})
    chart.set_x_axis(value_axis)  # in a bar chart the x axis is the horizontal value axis
    chart.set_y_axis(
        {
            "reverse": True,  # largest first, top to bottom...
            "crossing": "max",  # ...while keeping the value axis at the bottom
            "num_font": {"size": 9, "color": INK},
            "line": {"color": AXIS},
            "major_tick_mark": "none",
        }
    )
    chart.set_legend(
        {"position": "top", "font": {"size": 9, "color": INK_SECONDARY}}
        if len(series) > 1
        else {"none": True}
    )
    chart.set_chartarea({"border": {"none": True}})
    chart.set_size(CHART_SIZE)
    return chart


def _write_section(
    wb: Workbook, ws: Worksheet, fmt: _Formats, sheet: str, row: int, section: Section
) -> int:
    """Write a section's table and chart starting at `row`; return the next free row."""
    if section.heading:
        ws.write(row, 0, section.heading, fmt.section)
        row += 1
    if section.frame.empty:
        ws.write(row, 0, "No data.", fmt.note)
        return row + 3
    for c, col in enumerate(section.columns):
        ws.write(row, c, col.header, fmt.header)
    for r, record in enumerate(section.frame[[c.field for c in section.columns]].itertuples(False)):
        for c, (value, col) in enumerate(zip(record, section.columns, strict=True)):
            ws.write(row + 1 + r, c, value, fmt.for_kind(col.kind))
    first, last = row + 1, row + len(section.frame)

    fields = [c.field for c in section.columns]
    values = section.frame[[s.field for s in section.series]]
    max_value = values.sum(axis=1).max() if section.stacked else values.max().max()
    chart = _bar_chart(
        wb,
        sheet,
        first,
        last,
        0,
        [(s.label, fields.index(s.field), s.color) for s in section.series],
        section.chart_title,
        float(max_value),
        stacked=section.stacked,
    )
    ws.insert_chart(row, len(section.columns) + 1, chart)
    return row + max(len(section.frame) + 4, CHART_ROWS + 2)


def _report_sheet(
    wb: Workbook, fmt: _Formats, name: str, title: str, subtitle: str, sections: list[Section]
) -> None:
    ws = _add_sheet(wb, name)
    ws.write(0, 0, title, fmt.title)
    ws.write(1, 0, subtitle, fmt.subtitle)
    widths: dict[int, int] = {}
    for section in sections:
        for c, col in enumerate(section.columns):
            widths[c] = max(widths.get(c, 0), col.width)
    for c, width in widths.items():
        ws.set_column(c, c, width)
    row = 3
    for section in sections:
        row = _write_section(wb, ws, fmt, name, row, section)


def _heatmap_sheet(
    wb: Workbook,
    fmt: _Formats,
    name: str,
    title: str,
    subtitle: str,
    matrix: pd.DataFrame,
    row_papers: pd.Series,
    row_label: str,
) -> None:
    """A colour-scaled matrix (Excel has no heatmap chart); empty cells mean zero papers."""
    ws = _add_sheet(wb, name)
    ws.write(0, 0, title, fmt.title)
    ws.write(1, 0, subtitle, fmt.subtitle)
    if matrix.empty:
        ws.write(3, 0, "No data.", fmt.note)
        return
    header_row, first_col = 3, 2
    ws.set_row(header_row, 150)
    ws.set_column(0, 0, 34)
    ws.set_column(1, 1, 9)
    ws.set_column(first_col, first_col + len(matrix.columns) - 1, 6)
    ws.write(header_row, 0, row_label, fmt.header_plain)
    ws.write(header_row, 1, "Papers", fmt.header_plain)
    for c, col_name in enumerate(matrix.columns):
        ws.write(header_row, first_col + c, col_name, fmt.header_rotated)
    for r, row_name in enumerate(matrix.index):
        excel_row = header_row + 1 + r
        ws.write(excel_row, 0, row_name, fmt.text)
        ws.write(excel_row, 1, int(row_papers[row_name]), fmt.int)
        for c, value in enumerate(matrix.loc[row_name]):
            ws.write(excel_row, first_col + c, int(value), fmt.heat)

    cells = (
        header_row + 1,
        first_col,
        header_row + len(matrix),
        first_col + len(matrix.columns) - 1,
    )
    ws.conditional_format(
        *cells,
        {
            "type": "2_color_scale",
            "min_type": "num",
            "min_value": 0,
            "min_color": HEAT_LOW,
            "max_color": HEAT_HIGH,
        },
    )
    peak = int(matrix.to_numpy().max())
    if peak:  # white text where the fill gets dark
        ws.conditional_format(
            *cells,
            {
                "type": "cell",
                "criteria": ">=",
                "value": max(1, math.ceil(0.6 * peak)),
                "format": fmt.heat_strong,
            },
        )
    ws.freeze_panes(header_row + 1, first_col)


def _data_sheet(wb: Workbook, name: str, frame: pd.DataFrame, widths: dict[str, int]) -> None:
    """Raw data as an Excel table (filters, ready for pivot tables)."""
    ws = _add_sheet(wb, name, one_page=False)
    if frame.empty:
        ws.write(0, 0, "No data.")
        return
    frame = frame.astype(object).where(frame.notna(), "")
    ws.add_table(
        0,
        0,
        len(frame),
        len(frame.columns) - 1,
        {
            "data": frame.values.tolist(),
            "columns": [{"header": c} for c in frame.columns],
            "style": "Table Style Light 1",
        },
    )
    for c, column in enumerate(frame.columns):
        ws.set_column(c, c, widths.get(column, 14))
    ws.freeze_panes(1, 0)


def _wrapped_row(
    ws: Worksheet, row: int, text: str, cell_format, chars_per_line: int = 125
) -> None:
    ws.merge_range(row, 1, row, 6, text, cell_format)
    ws.set_row(row, 15 * math.ceil(len(text) / chars_per_line) + 4)


# --------------------------------------------------------------------------------------------
# Sheets
# --------------------------------------------------------------------------------------------

SHEET_GUIDE = [
    ("Diseases", "Top conditions and infection types"),
    ("Treatments", "Top drugs: used as therapy vs. only tested; drug classes"),
    ("Drug groups", "How each drug group is discussed: as therapy or only as a test result"),
    ("Pathogens", "Most studied organisms"),
    ("Resistance genes", "Gene families and carbapenemase classes"),
    ("Geography", "Where the research comes from (first author's country)"),
    ("Disease x Treatment", "Which therapies are discussed for which conditions"),
    ("Pathogen x Treatment", "Which therapies are discussed for which organisms"),
    ("Pathogen x Gene", "Which resistance genes are found in which organisms"),
    ("Papers, Entities", "The underlying data, ready for filtering and pivot tables"),
]


def _summary_sheet(wb: Workbook, fmt: _Formats, analysis: Analysis) -> None:
    ws = _add_sheet(wb, "Summary")
    ws.set_column(0, 0, 2)
    ws.set_column(1, 6, 22)
    meta = analysis.metadata
    term = parse_qs(urlsplit(meta.get("search_url", "")).query).get("term", [""])[0]
    ws.write(0, 1, f"PubMed insights: {term or 'research papers'}", fmt.title)
    ws.write(
        1,
        1,
        f"{len(analysis.papers)} papers from PubMed (source: {meta.get('source', 'n/a')}) - "
        f"entities extracted with {meta.get('llm_model', 'an LLM')} - generated {date.today()}",
        fmt.subtitle,
    )

    kpis = [
        (analysis.n_analysed, "papers analysed"),
        (analysis.of_type("disease", specific=True)["name"].nunique(), "distinct conditions"),
        (
            analysis.of_type("treatment", "therapy", specific=True)["name"].nunique(),
            "distinct drugs/interventions used as therapy",
        ),
        (analysis.of_type("pathogen", specific=True)["name"].nunique(), "distinct pathogens"),
        (analysis.of_type("resistance_gene")["pmid"].nunique(), "papers naming a resistance gene"),
        (len(analysis.country_ranking()), "countries (first author)"),
    ]
    for c, (value, label) in enumerate(kpis, start=1):
        ws.write(3, c, int(value), fmt.kpi_value)
        ws.write(4, c, label, fmt.kpi_label)
    ws.set_row(3, 30)

    row = 6
    ws.write(row, 1, "Key findings", fmt.section)
    for finding in key_findings(analysis):
        row += 1
        _wrapped_row(ws, row, f"•  {finding}", fmt.wrap)

    row += 2
    ws.write(row, 1, "Sheets", fmt.section)
    for sheet, description in SHEET_GUIDE:
        row += 1
        ws.write(row, 1, sheet, fmt.text)
        ws.merge_range(row, 2, row, 6, description, fmt.text)

    row += 2
    ws.write(row, 1, "Method notes", fmt.section)
    notes = [
        "Counts are numbers of papers mentioning an entity (each paper counts once per entity).",
        "Only entities whose text was found in the abstract are counted (hallucination guard); "
        "names are normalised so spelling variants count together. Rankings of individual "
        "entities leave out generic terms ('infections', 'antibiotics') and drug-class names "
        "('carbapenems'); drug classes have their own chart.",
        "Therapy = a drug given, recommended or evaluated as a treatment. Susceptibility only = "
        "the drug is named only in describing what isolates are resistant/susceptible to.",
        analysis.search_window_note(),
    ]
    for note in notes:
        row += 1
        _wrapped_row(ws, row, note, fmt.note)


def _treatment_sheets(wb: Workbook, fmt: _Formats, analysis: Analysis) -> None:
    treatments = Section(
        frame=analysis.treatment_table().head(TOP_N),
        columns=[
            Col("Treatment", "name", width=30),
            Col("Drug class", "category", width=34),
            Col("As therapy", "therapy", "int"),
            Col("Susceptibility only", "susceptibility_only", "int"),
            Col("Total papers", "total", "int"),
        ],
        chart_title=f"Top {TOP_N} drugs and interventions by number of papers",
        series=[
            Series("As therapy", "therapy", BLUE),
            Series("Susceptibility profile only", "susceptibility_only", ORANGE),
        ],
        stacked=True,
    )
    classes = Section(
        heading="Drug classes discussed as therapy",
        frame=analysis.category_ranking("treatment", "therapy"),
        columns=[Col("Drug class", "category", width=30), Col("Papers", "papers", "int")],
        chart_title="Drug classes discussed as therapy",
        series=[Series("Papers", "papers")],
    )
    _report_sheet(
        wb,
        fmt,
        "Treatments",
        "Treatments: used as therapy vs. only tested for susceptibility",
        "Therapy = given, recommended or evaluated as a treatment. Susceptibility only = named "
        "only when describing what isolates are resistant/susceptible to. Individual drugs only.",
        [treatments, classes],
    )
    groups = analysis.drug_group_table()
    _report_sheet(
        wb,
        fmt,
        "Drug groups",
        "How are the main drug groups discussed?",
        "Papers mentioning a drug group, split by whether any of its drugs is discussed as therapy "
        "or the group appears only in susceptibility results.",
        [
            Section(
                frame=groups,
                columns=[
                    Col("Drug group", "group", width=44),
                    Col("As therapy", "therapy", "int"),
                    Col("Susceptibility only", "susceptibility_only", "int"),
                    Col("Papers", "total", "int"),
                    Col("Therapy share", "therapy_share", "pct"),
                ],
                chart_title="Drug groups: discussed as therapy vs. only tested",
                series=[
                    Series("As therapy", "therapy", BLUE),
                    Series("Susceptibility profile only", "susceptibility_only", ORANGE),
                ],
                stacked=True,
            )
        ],
    )


def _ranking_section(
    frame: pd.DataFrame, label: str, plural: str, category: str | None = None, width: int = 34
) -> Section:
    columns = [Col(label, "name", width=width)]
    if category:
        columns.append(Col(category, "category", width=32))
    columns += [Col("Papers", "papers", "int"), Col("% of papers", "share", "pct")]
    top = frame.head(TOP_N)
    return Section(
        frame=top,
        columns=columns,
        chart_title=f"Top {len(top)} {plural} by number of papers",
        series=[Series("Papers", "papers")],
    )


def _category_section(frame: pd.DataFrame, heading: str, label: str) -> Section:
    return Section(
        heading=heading,
        frame=frame,
        columns=[Col(label, "category", width=34), Col("Papers", "papers", "int")],
        chart_title=heading,
        series=[Series("Papers", "papers")],
    )


def _matrix(
    analysis: Analysis, row_type: str, col_type: str, col_context: str | None
) -> tuple[pd.DataFrame, pd.Series]:
    rows = analysis.ranking(row_type).head(MATRIX_ROWS)
    cols = analysis.ranking(col_type, col_context)["name"].head(MATRIX_COLS).tolist()
    if rows.empty or not cols:
        return pd.DataFrame(), pd.Series(dtype=int)
    names = rows["name"].tolist()
    matrix = analysis.cooccurrence(row_type, names, col_type, cols, col_context)
    return matrix, rows.set_index("name")["papers"]


def build_workbook(output_dir: Path) -> Path:
    """Create `visual_analysis.xlsx` in `output_dir` from the CSVs there; return its path."""
    analysis = Analysis.from_output_dir(output_dir)
    path = output_dir / WORKBOOK_NAME
    with atomic_output(path) as tmp:
        wb = xlsxwriter.Workbook(str(tmp))
        fmt = _Formats(wb)
        _summary_sheet(wb, fmt, analysis)
        _report_sheet(
            wb,
            fmt,
            "Diseases",
            "Diseases and conditions",
            "Clinical syndromes named in the abstracts, without organism or resistance qualifiers. "
            f"Generic mentions ('bacterial infection', {analysis.generic_papers('disease')} "
            "papers) are left out.",
            [
                _ranking_section(
                    analysis.ranking("disease"),
                    "Disease / condition",
                    "diseases and conditions",
                    "Category",
                ),
                _category_section(
                    analysis.category_ranking("disease"), "Infection types", "Category"
                ),
            ],
        )
        _treatment_sheets(wb, fmt, analysis)
        _report_sheet(
            wb,
            fmt,
            "Pathogens",
            "Pathogens",
            "Organisms named in the abstracts (species, or genus/group when no species is given).",
            [_ranking_section(analysis.ranking("pathogen"), "Pathogen", "pathogens")],
        )
        _report_sheet(
            wb,
            fmt,
            "Resistance genes",
            "Resistance genes",
            "Gene families (variants grouped, e.g. KPC-2/KPC-3 -> KPC) and their carbapenemase "
            "class.",
            [
                _ranking_section(
                    analysis.ranking("resistance_gene"),
                    "Gene family",
                    "resistance gene families",
                    "Carbapenemase class",
                    width=20,
                ),
                _category_section(
                    analysis.category_ranking("resistance_gene"), "Carbapenemase classes", "Class"
                ),
            ],
        )
        countries = analysis.country_ranking()
        _report_sheet(
            wb,
            fmt,
            "Geography",
            "Where does the research come from?",
            "Country of the first author's first affiliation (best effort; "
            f"{len(analysis.papers) - int(countries['papers'].sum())} papers without a "
            "recognisable country are left out).",
            [
                Section(
                    frame=countries.head(TOP_N),
                    columns=[
                        Col("Country", "country", width=24),
                        Col("Papers", "papers", "int"),
                        Col("% of papers", "share", "pct"),
                    ],
                    chart_title=f"Top {min(TOP_N, len(countries))} countries by number of papers",
                    series=[Series("Papers", "papers")],
                )
            ],
        )
        heatmap_note = "Each cell = number of papers mentioning both. Darker = more; empty = none."
        for name, title, row_type, col_type, col_context, row_label, columns in (
            (
                "Disease x Treatment",
                "Conditions x therapies (co-occurrence)",
                "disease",
                "treatment",
                "therapy",
                "Disease / condition",
                "the most discussed therapies",
            ),
            (
                "Pathogen x Treatment",
                "Pathogens x therapies (co-occurrence)",
                "pathogen",
                "treatment",
                "therapy",
                "Pathogen",
                "the most discussed therapies",
            ),
            (
                "Pathogen x Gene",
                "Pathogens x resistance genes (co-occurrence)",
                "pathogen",
                "resistance_gene",
                None,
                "Pathogen",
                "the most frequent gene families",
            ),
        ):
            matrix, row_papers = _matrix(analysis, row_type, col_type, col_context)
            _heatmap_sheet(
                wb,
                fmt,
                name,
                title,
                f"{heatmap_note} Columns: {columns}.",
                matrix,
                row_papers,
                row_label,
            )
        _data_sheet(
            wb,
            "Papers",
            analysis.papers,
            {
                "pmid": 10,
                "title": 60,
                "url": 38,
                "journal": 30,
                "diseases": 40,
                "treatments": 40,
                "antibiotics_in_susceptibility_profile": 40,
                "pathogens": 40,
                "abstract": 80,
            },
        )
        _data_sheet(
            wb, "Entities", load_entities(output_dir), {"name": 32, "mention": 40, "category": 30}
        )
        wb.close()
    return path
