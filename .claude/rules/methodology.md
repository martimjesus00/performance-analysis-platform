---
paths:
  - "pap/analysis/**"
  - "pap/model/phases.py"
  - "pap/model/availability.py"
  - "docs/METHODOLOGY.md"
  - "docs/DECISIONS.md"
  - "config/settings.json"
---
# Methodology (offensive-phase model)

- Authoritative definitions: `docs/METHODOLOGY.md`; open decisions: `docs/DECISIONS.md`. Reference skill: `offensive-model`.
- **Phase → moment → topic.** Offensive phase only (Phase 1). Moments: build-up (`d < moments.build_up_max_m`), progression, finishing. Structure ≠ formation.
- **Every threshold is a key in `config/settings.json`** with a one-line meaning in `pap/config.py`'s schema. Adding a key = schema entry + test.
- **No unapproved interpretation in production code.** If a change alters what a football concept means (new category, new rule for set pieces, changed threshold meaning), write the proposal in `docs/DECISIONS.md` and stop for approval. Pending items are listed in `project_status.json` (`awaiting_approval`).
- **Set pieces:** the confidential definition in `private/` (D-011) when installed, otherwise provisional rule A (every possession that starts from a corner, any free kick or a penalty is excluded as a whole). Never copy the confidential rules or thresholds into versioned files; the public tests pin rule A (`PAP_SET_PIECE_RULES=provisional`).
- **Evidence with every result:** sample size, confidence label, visibility basis (observed / mixed / estimated), and the definition version.
- **Availability:** compute on-pitch players with `pap/model/availability.py`; never infer it from tracking presence alone.
