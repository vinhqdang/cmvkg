# CMVKG-Guard: Trustworthy Vision-Language Models

> **Published:** Dang, Q.-V., Nguyen, N.-S.-A., Vo, T.-B.-D., Dinh, M. N., Le, D., Vu, H. V., & Nguyen, P. L. (2026). Real-time hallucination correction in vision-language models using dynamic knowledge graph verification. *Discover Artificial Intelligence*, 6, 1607. [https://doi.org/10.1007/s44163-026-01778-z](https://doi.org/10.1007/s44163-026-01778-z)

## Citation

If you use this code or build on this work, please cite the paper:

```bibtex
@article{dang2026cmvkgguard,
  title   = {Real-time hallucination correction in vision-language models using dynamic knowledge graph verification},
  author  = {Dang, Quang-Vinh and Nguyen, Ngoc-Son-An and Vo, Thi-Bich-Diem and Dinh, Minh Ngoc and Le, Dat and Vu, Hoang Viet and Nguyen, Phuong Lan},
  journal = {Discover Artificial Intelligence},
  volume  = {6},
  pages   = {1607},
  year    = {2026},
  doi     = {10.1007/s44163-026-01778-z},
  url     = {https://doi.org/10.1007/s44163-026-01778-z}
}
```

## Project Summary

CMVKG-Guard is a research project focused on developing a novel framework for detecting and correcting hallucinations in Vision-Language Models (VLMs). The project is documented in `paper1/research_proposal.md` and `paper1/research_summary.md`.

## Documented Ideas

**Core Innovation**: A training-free, real-time hallucination detection and mitigation system with three key components:

### 1. Dynamic Hierarchical Multimodal Knowledge Graph (DH-MMKG)
- Self-constructing knowledge graphs that build during inference
- Visual scene graph construction from images
- External knowledge enrichment via WikiData/ConceptNet
- Three-level hierarchy: Objects → Scene Relations → Reasoning Chains

### 2. Cross-Modal Verification Engine (CMVE)
- Three-layer verification system that validates each token:
    - **Layer 1**: Visual-Textual Alignment (30% weight)
    - **Layer 2**: Knowledge Graph Grounding (40% weight)
    - **Layer 3**: Reasoning Chain Verification (30% weight)
- Computes Unified Verification Score (UVS) for each token

### 3. Adaptive Confidence Calibration with Real-Time Correction (ACC-RTC)
- Dynamic threshold adjustment based on query complexity, domain, etc.
- Real-time token replacement when hallucinations are detected
- Knowledge-grounded alternatives with explanation traces

## Implementation Status

`paper1/cmvkg_guard/` is a minimal research prototype for running CMVKG-Guard with LLaVA-1.5.

- **Implemented:** DETR object detection with box-based spatial relations, ConceptNet lookup, CLIP similarity, entity matching against the graph, weighted verification score, threshold check, and LLaVA-1.5 token generation and candidate log-probability scoring.
- **Simplified:** the visual attention ratio, spatial score, and relation-path score use fixed defaults; reasoning verification uses text overlap on graph edges.
- **Not included:** drivers for models other than LLaVA-1.5, and the evaluation code and raw logs for the POPE, CHAIR, MMHalBench, MedHallBench, InfoSeek, KVQA and ablation results.

## Papers

1. **Paper 1 — "Real-time hallucination correction in vision-language models using dynamic knowledge graph verification" (CMVKG-Guard).** Published in *Discover Artificial Intelligence* 6, 1607 (7 August 2026), [doi:10.1007/s44163-026-01778-z](https://doi.org/10.1007/s44163-026-01778-z). Code and manuscript in [`paper1/`](paper1/).
2. **Paper 2 — "Certified Correction of Object Hallucinations in Vision–Language Models" (CCRC).** Under review. Everything is in [`paper2/`](paper2/); code, data and manuscript source are in `paper2/conformal_followup/`, which the manuscript refers to as `conformal_followup`.

## Usage

To run the demonstration script:

```bash
cd paper1
python run_demo.py
```
