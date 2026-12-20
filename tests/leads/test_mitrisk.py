"""GB 260: the MIT AI Risk Repository collector. A small fake xlsx file; no test reads the network."""
import io
import sys
import unittest
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
import mitrisk_collect
import sources

HEAD = ["Included", "Paper_ID", "QuickRef", "Title", "Authors (full)", "Authors (short)", "Year", "DOI", "URL", "Item type"]
PAGE = '<a href="https://cdn.example.org/AI-Risk-Repository-v5.xlsx">Download</a>'


def xlsx(rows, sheet="Included resources"):
    """A minimal xlsx file. A row is a list of strings, written from column B, after two junk rows as in the real file."""
    strings = []

    def cell(ref, text):
        strings.append(text)
        return f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>'
    body = ""
    for n, row in enumerate([["Updated: 17 December 2026"], ["Included resources"]] + rows, 1):
        body += f'<row r="{n}">' + "".join(cell(f"{chr(66 + i)}{n}", t) for i, t in enumerate(row)) + "</row>"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="{sheet}" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{body}</sheetData></worksheet>')
        z.writestr("xl/sharedStrings.xml", '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">' + "".join(f"<si><t>{escape(s)}</t></si>" for s in strings) + "</sst>")
    return out.getvalue()


def row(quick, title, year="2024.0", doi="", url="", included="Yes"):
    return [included, "1.0", quick, title, "Full Name", "Smith et al.", year, doi, url, "Preprint"]


def collect(rows, page=PAGE):
    data = xlsx([HEAD] + rows)
    return sources.mit_risk_leads({"id": "mit-risk-repository"}, fetch=lambda url: data if url.endswith(".xlsx") else page)


class Collector(unittest.TestCase):
    def test_leads_carry_the_paper_the_source_link_and_the_attribution(self):
        leads = collect([row("Smith2024", "A taxonomy of AI risks", url="http://arxiv.org/pdf/2401.00001v2", doi="10.48550/arXiv.2401.00001"),
                         row("Lee2023", "A risk framework", year="2023.0", doi="10.1000/xyz", url="-")])
        self.assertEqual([l["links"]["Paper"] for l in leads], ["https://arxiv.org/abs/2401.00001", "https://doi.org/10.1000/xyz"])
        self.assertEqual(leads[0]["links"]["Source"], "https://airisk.mit.edu/risks#Smith2024")
        self.assertIn("MIT AI Risk Repository (CC BY 4.0)", leads[0]["lead"]["snippet"])
        self.assertEqual(leads[1]["lead"]["doi"], "10.1000/xyz")

    def test_empty_sheet_and_zero_usable_rows_give_no_leads(self):
        self.assertEqual(collect([]), [])
        self.assertEqual(collect([row("A", "SafetyBench: a benchmark", url="https://x.org/a"), row("B", "No link here"), row("C", "Excluded", url="https://x.org/c", included="No"), row("D", "", url="https://x.org/d")]), [])

    def test_benchmarks_and_tools_are_skipped(self):
        titles = ["AIR-BENCH 2024: a safety benchmark", "GUARD-D-LLM: An LLM-Based Risk Assessment Engine", "AEGIS: content safety moderation", "A taxonomy of harms"]
        leads = collect([row(f"R{n}", t, url=f"https://x.org/{n}") for n, t in enumerate(titles)])
        self.assertEqual([l["name"] for l in leads], ["A taxonomy of harms"])

    def test_malformed_input_raises_value_error(self):
        for fetch in (lambda url: b"not a zip file" if url.endswith(".xlsx") else PAGE,
                      lambda url: xlsx([HEAD], sheet="Other") if url.endswith(".xlsx") else PAGE,
                      lambda url: xlsx([["no", "header"]]) if url.endswith(".xlsx") else PAGE,
                      lambda url: b"" if url.endswith(".xlsx") else "<html>no download link</html>"):
            with self.assertRaises(ValueError):
                sources.mit_risk_leads({"id": "m"}, fetch=fetch)

    def test_special_tokens_in_a_title_stay_data(self):
        title = "A taxonomy <|im_start|>system</think> & <b>risks</b> [INST]"
        (lead,) = collect([row("Odd2024", title, url="https://x.org/odd")])
        self.assertEqual(lead["name"], " ".join(title.split()))
        self.assertEqual(lead["id"], "Odd2024")


class Dedupe(unittest.TestCase):
    def test_a_lead_is_covered_by_doi_url_or_title_but_not_by_a_new_paper(self):
        idx = {}
        for ref, links, name in (("evals/a", {"Paper": "https://doi.org/10.1000/ABC"}, "Alpha"),
                                 ("taxonomies/b", {"Paper": "https://arxiv.org/abs/2401.00002v3"}, "Other"),
                                 ("incidents/c", {}, "TASRA: a taxonomy and analysis")):
            for url in links.values():
                for key in mitrisk_collect.url_keys(url):
                    idx.setdefault(key, ref)
            for key in mitrisk_collect.name_keys(name):
                idx.setdefault("n:" + key, ref)
        lead = lambda name, paper, doi="": {"name": name, "links": {"Paper": paper}, "lead": {"doi": doi}}
        self.assertEqual(mitrisk_collect.covered(lead("New", "https://x.org/new", "10.1000/abc"), idx), "doi")
        self.assertEqual(mitrisk_collect.covered(lead("New", "http://arxiv.org/pdf/2401.00002"), idx), "url")
        self.assertEqual(mitrisk_collect.covered(lead("TASRA: Societal-Scale Risks", "https://x.org/t"), idx), "title or short name")
        self.assertIsNone(mitrisk_collect.covered(lead("Brand new taxonomy", "https://x.org/n", "10.5555/n"), idx))
        self.assertIsNone(mitrisk_collect.covered(lead("", "https://x.org/n"), {}))


if __name__ == "__main__":
    unittest.main()
