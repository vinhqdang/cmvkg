# Submission log: Array, ARRAY-D-26-08345

- Reached Array by transfer from Machine Learning with Applications. The submitted version is `submission_mlwa/`, source `conformal_followup/manuscript_mlwa/`.
- Decision 2026-12-29: revise and resubmit, one reviewer, four comments. Revision due 2027-01-19. 
- **Revision submitted 2026-12-30 as ARRAY-D-26-08345R1.** Package as of commit `c5750fd`.
- **Accepted for publication in Array, December 2026** (handling editor: Prof. Muhamad Akrom). Next: publisher contact, proofs, DOI. Corresponding author: Minh Ngoc Dinh; Quang-Vinh Dang is the submitting author in Editorial Manager. Check this on the proof.
- After acceptance, all 89 references were checked against arXiv, Crossref and OpenAlex. Nine entries and one sentence were corrected in `conformal_followup/manuscript_array/`; the accepted PDF in this folder does not have them. Ask for them at proof stage: `PROOF_CORRECTIONS.txt`.
- Revised source: `conformal_followup/manuscript_array/`. Primary analysis: `conformal_followup/revision/exp_large.py` on 6,000 COCO images (plan and questions `make_coco_large.py`, `coco_large_questions.json`; signals `conformal_followup/coco_large_{llava,qwen}.jsonl`). Newer-model check: `exp_newer.py`, `coco_large_{ov25,qwen38}.jsonl`. Other new analyses: `conformal_followup/revision/exp_unit.py`, `exp_unit_sim.py`, `exp_overlap.py`, `exp_transfer.py`, `exp_origid.py` (sensitivity to the two duplicated AMBER photographs, which every other script merges); tables and figures `make_tables_array.py`; numbering of the response letter `fill_response.py` (template `template/response-template.tex`).

| File (prefix `Dang_CCRC_ARRAY-D-26-08345_`) | Use |
|---|---|
| `response-to-reviewers.pdf` | point-by-point response |
| `replies-to-paste.txt` | the same replies, plain text, for the reply boxes of the review platform |
| `revised-manuscript.pdf` | clean manuscript |
| `marked-changes.pdf` | manuscript with changes marked against the submitted version |
| `latex-source.zip` | LaTeX source, flat: `manuscript.tex` and six PNG figures (built by `conformal_followup/revision/flatten.py`) |
| `cover-letter.pdf`, `highlights.docx` (also `.pdf`), `author-statement.pdf` | other items |

Points raised when the system-built PDF was checked before approval; the final PDF was not checked again, so confirm them on the submitted version:
- The abstract in the form was still the one of the first submission.
- The author statement was the one written for Machine Learning with Applications.
- The marked version was not in the built PDF.
- Corresponding author: Editorial Manager listed Quang-Vinh Dang; the manuscript, cover letter and author statement list Minh Ngoc Dinh.
- The response letter and pasted replies needed the page numbers of the system-built PDF (Table 9 on p. 32, Table 15 on p. 41).

Until the decision: do not rewrite the git history. The manuscript cites the commits `e5316aa` and `1a485ef` (analysis plans).
