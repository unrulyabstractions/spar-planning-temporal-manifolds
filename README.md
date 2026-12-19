# Planning Temporal Manifolds

SPAR Fall 2026 project. **Final report:** [Steering Time Horizon with Centroid Interventions (PDF)](report/final_report/report.pdf).

Language models represent time horizons in the residual stream as an ordinal, non-linear manifold. This project asks
what that representation does: in decisions where a stated horizon determines the rational choice, can we set the
horizon the model acts on by writing a point of the manifold into its activations?

## Authors

**Mentors**

| Name | Email |
| --- | --- |
| Ian Rios-Sialer | iansebas@umich.edu |
| Shantanu Darveshi | shantanu.darveshi@gmail.com |
| Justin Shenk | shenk.justin@gmail.com |

**Mentees**

| Name | Email |
| --- | --- |
| Jared Eng-Denbaars | jengdenbaars@gmail.com |
| Alan McIntyre | alan@codereclaimers.com |
| Augusto Nicola | anicola@dc.uba.ar |
| Soham Takawadekar | sohamtakawadekar17@outlook.com |

## Main results

The method is **temporal centroid steering**. In Gemma 4 31B, the stated horizon is held at the unit token " years"
at layer 20. We replace that activation with the mean activation of many prompts that state the target horizon. The
criteria were pre-registered: [the rules](experiments/main_experiment/RULES_DRAFT.md) (v3) were frozen in commit
`6e094ab` on 2026-12-04, while the run was going and before anyone had seen its output, and are unchanged since. The
file keeps its working name, `RULES_DRAFT.md`, because the final report and the report cards cite it.

- **It sets the horizon.** 90.5% of choices follow the target, against 51.8% without intervention (pre-registered
  gain +38.6 points [33.4, 43.9]; 200 test prompts, 2968 prompt-target pairs, intervals bootstrapped over prompt
  pairs). That matches patching each prompt with its own counterfactual activation and
  beats size-matched random and shuffled controls. It does not bias choices towards the delayed option, and it
  extends to horizons left out of the centroids.
- **Following the curve matters.** It beats linear steering along contrastive (CAA) and probe directions, and it
  beats a straight line fitted through the same centroids by 7.3 points.
- **It replicates on phi-4** (+37.5 [32.8, 42.2]), but there the advantage over the line is only 1.8 points.
- **Transfer is partial.** Centroids from household-investment prompts carry over to city-planning and fund-manager
  prompts, and only weakly to public health, where rewriting the stated horizon in the text also works less well.
- **Explanations don't follow.** When steering changes a choice, the model's explanation still cites the horizon
  written in the prompt.

Scope: two-option choices with a horizon stated in years, thinking off. Horizons the model has to infer, and
monitoring, are future work. See the report's Discussion.

## Reproduce

- **Score the main run** (about a second; needs numpy and `huggingface_hub`): download the run's outputs from Hugging Face (33 MB, checksummed)
  and run `report_card.py`. The commands are in
  [`experiments/main_experiment/README.md`](experiments/main_experiment/README.md#reproduce-the-headline-card); the card
  comes out identical to the committed [`reports/main_20261204.md`](experiments/main_experiment/reports/main_20261204.md).
- **Rerun the model**: one 80 GB GPU (H100) for an estimated 4 hours, with `experiments/steering/steer_horizon.py`. The
  exact command and its inputs are §0 of the rules.

## Repository map

To check the headline result, read the final report, then `experiments/main_experiment/` (rules, report cards, results
page) and `experiments/steering/` (the code). `exploratory/` holds earlier and side studies; the headline result does
not depend on it.

**`report/`**: the write-ups.
- `final_report/`: the final report, as a PDF and its LaTeX source.
- `midterm_report/`: the midterm report.
- `final_figs/`, `figstyle/`: report figures and their shared plotting style.

**`experiments/`**: the main experiment.
- `main_experiment/`: the main Gemma 4 31B run (thinking off): pre-registered rules, cross-model (phi-4) and
  transfer runs, and an explainer page.
- `steering/`: centroid and linear steering, activation patching and the readout (`steer_horizon.py`).
- `prompt_bank/`: the prompt banks, checks, baseline model runs and a review page.
- `evaluation/`: the shared random baselines and the evaluation runner.

**`design/`**: design documents.
- `evaluation_design/`, `extraction_design/`: the design of the evaluation and of the activation-extraction pipeline.
- `steering_scenarios/`: Augusto's groundwork on steering in realistic planning and advice tasks.
- `PromptDefinitions/`: the inventory of prompt types.

**`exploratory/`**: exploratory studies and individual work.
- `jared/`: Qwen3-8B with thinking on, plus autoresearch experiments.
- `alan/`: snapshot of Alan's working repository (earlier experiments).
- `relevance_aware_decoder/`, `multiturn_planning/`, `phrasing_study/`: Augusto's exploratory studies.

## Data

- Main run outputs (Gemma 4 31B, 2026-12-04):
  [CodeReclaimers/spar-steering-gemma-4-31b](https://huggingface.co/datasets/CodeReclaimers/spar-steering-gemma-4-31b).
  Download and checksum steps are in `experiments/main_experiment/explainer/index.html`.
- Activations:
  [CodeReclaimers/spar-planning-temporal-manifolds-activations](https://huggingface.co/datasets/CodeReclaimers/spar-planning-temporal-manifolds-activations).
