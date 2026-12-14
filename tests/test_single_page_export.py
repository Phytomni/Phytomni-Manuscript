"""Regression coverage for Chromium's white overflow sheet in single-panel PDFs."""

import hashlib

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, FloatObject, NameObject
import pytest

from scripts import reproduce_execution as execution

FIG2B = "Fig. 2/output/fig.2b.phytobench-data.bar.pdf"
CHART = b"0 0 m 10 10 l S\n"
OVERFLOW = (b".23999999 0 0 -.23999999 0 588 cm\nq\n0 0 6595.833 2447.6479 re\nW* n\nq\n"
            b"3.1259873 0 0 3.1259873 0 -2447.6479 cm\n1 1 1 RG 1 1 1 rg\n/G3 gs\n"
            b"0 0 2110 784 re\nf\nQ\nQ\n")


def pdf(tmp_path, streams, *, rel=FIG2B, annotated=False, blend="/Normal", encrypted=False):
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    writer = PdfWriter()
    writer.add_metadata({"/Creator": "Chromium", "/Producer": "Skia/PDF m88"})
    for content in streams:
        page = writer.add_blank_page(width=100, height=80)
        stream = DecodedStreamObject()
        stream.set_data(content)
        page.replace_contents(stream)
        page["/Resources"][NameObject("/ExtGState")] = DictionaryObject({
            NameObject("/G3"): DictionaryObject({NameObject("/ca"): FloatObject(1),
                                                 NameObject("/BM"): NameObject(blend)})})
    if annotated:
        from pypdf.annotations import Text
        writer.add_annotation(len(streams) - 1, Text(rect=(1, 1, 8, 8), text="review"))
    if encrypted:
        writer.encrypt("", owner_password="owner")
    writer.write(path)
    return path


def test_drop_only_known_sheet_before_hashing(tmp_path):
    path = pdf(tmp_path, [CHART, OVERFLOW])
    info = execution.prepare_artifact(tmp_path, FIG2B)
    assert info["pages"] == 1 and info["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    reader = PdfReader(path, strict=True)
    assert len(reader.pages) == 1
    assert reader.pages[0].get_contents().get_data() == CHART
    assert tuple(reader.pages[0].mediabox) == (0, 0, 100, 80)
    assert execution.prepare_artifact(tmp_path, FIG2B)["sha256"] == info["sha256"]


@pytest.mark.parametrize("suffix", [
    FIG2B,
    "Supplementary Fig. 17/output/supplementary_fig.17a.model.paperbench-mp.line.pdf",
])
def test_nested_lookalikes_are_not_normalized(tmp_path, suffix):
    rel = f"Fig. 1/output/{suffix}"
    path = pdf(tmp_path, [CHART, OVERFLOW], rel=rel)
    original = path.read_bytes()
    with pytest.raises(execution.ArtifactError, match="expected one unencrypted figure page"):
        execution.prepare_artifact(tmp_path, rel)
    assert path.read_bytes() == original


@pytest.mark.parametrize(("extra", "options"), [
    ([CHART], {}), ([OVERFLOW + CHART], {}), ([OVERFLOW], {"annotated": True}),
    ([OVERFLOW], {"blend": "/Multiply"}), ([OVERFLOW, OVERFLOW], {}),
    ([OVERFLOW.replace(b"1 1 1 rg", b"1 0 0 rg")], {}),
    ([OVERFLOW], {"encrypted": True}),
])
def test_never_discard_uncertain_or_nonempty_pages(tmp_path, extra, options):
    path = pdf(tmp_path, [CHART, *extra], **options)
    original = path.read_bytes()
    with pytest.raises(execution.ArtifactError):
        execution.prepare_artifact(tmp_path, FIG2B)
    assert path.read_bytes() == original


@pytest.mark.parametrize("panel, text, accepted", [
    ("a.model.paperbench-mp", b"", True),
    ("b.model.paperbench-as", b"", True),
    ("c.model.paperbench-cr", b"", True),
    ("d.model.paperbench-ng", b"", True),
    ("e.model.paperbench-pc", b"", True),
    ("a.model.paperbench-ng", b"", False),
    ("a.model.paperbench-mp", b"(review) Tj", False),
])
def test_empty_clipped_text_only_in_known_supplementary_exports(tmp_path, panel, text, accepted):
    extra = b"q 0 0 6000 3.125 re W* n q 3 0 0 3 0 -1693 cm /G3 gs BT " + text + b" ET Q Q"
    rel = f"Supplementary Fig. 17/output/supplementary_fig.17{panel}.line.pdf"
    pdf(tmp_path, [CHART, OVERFLOW + extra], rel=rel)
    if accepted:
        assert execution.prepare_artifact(tmp_path, rel)["pages"] == 1
    else:
        with pytest.raises(execution.ArtifactError):
            execution.prepare_artifact(tmp_path, rel)


@pytest.mark.parametrize("pages", [[OVERFLOW], [CHART, OVERFLOW], [CHART, CHART]])
def test_read_only_validation_rejects_blank_or_multipage_output(tmp_path, pages):
    path = pdf(tmp_path, pages)
    original = path.read_bytes()
    with pytest.raises(execution.ArtifactError):
        execution.inspect_artifact(path)
    assert path.read_bytes() == original
