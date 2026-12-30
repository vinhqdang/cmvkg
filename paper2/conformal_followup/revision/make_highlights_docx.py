"""Writes the journal highlights (one bullet each, at most 85 characters) as a Word file."""
import os, datetime
from docx import Document
from docx.shared import Pt
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "submission_array", "Dang_CCRC_ARRAY-D-26-08345_highlights")
h = [l.strip() for l in open(P + ".txt", encoding="utf-8") if l.strip()]; assert 3 <= len(h) <= 5 and all(len(x) <= 85 for x in h)
d = Document(); d.styles["Normal"].font.name = "Times New Roman"; d.styles["Normal"].font.size = Pt(12)
r = d.add_paragraph().add_run("Highlights"); r.bold = True; r.font.size = Pt(14)
for x in h: d.add_paragraph(x, style="List Bullet")
c = d.core_properties; c.author = c.last_modified_by = "Quang-Vinh Dang"; c.title = "Highlights"; c.comments = ""; c.created = c.modified = datetime.datetime.now()
d.save(P + ".docx"); print([len(x) for x in h])
