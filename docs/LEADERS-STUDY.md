# Inference Lab leader study

This repository is the source-alignment point for the live SZLHOLDINGS inference Space. “Leader” means the pinned, inspectable component that owns a decision boundary; it does not mean an autonomous agent may publish or execute an external action.

## Bound leaders

| Boundary | Leader | Evidence |
|---|---|---|
| Repository source | GitHub protected main | SZL_GITHUB_SOURCE.json |
| HF deployment baseline | SZLHOLDINGS/szl-model-inference-lab revision e0ba012dfdd87c1d417bf26b2f317e59f72bb681 | .well-known/szl-source.json |
| Inference controller | szl-holdings/szl-forge revision 9f227f6a10dac178b29130c742c98451b6ed8391 | requirements.txt, release.json |
| Retrieval/grounding | szl-holdings/szl-second-brain revision 1d3960c69235f117b7ec2b5ea97472f81fb588f5 | requirements.txt, release.json |
| Safety witness | szl-holdings/szl-nemo revision 810231a531188bb569e3faa17396386eb0a5e260 | requirements.txt, release.json |
| Model artifact | SZLHOLDINGS/SZL-Khipu-1.5B-GGUF at its immutable revision | README.md, release.json |
| Formula authority | Formula Atlas contract with eight locked proven IDs | formula_atlas_contract.py |
| Action authority | Human/protected promotion gate | SZL_GITHUB_SOURCE.json |

## Orchestration roles

Nemotron is the planner and reviewer. Kimi Pro is a manual worker whose output is advisory until it passes schema, diff, test, and receipt gates. Ollama is the local inference transport. Desktop Commander performs bounded device work and records its outcome. None of these roles can bypass protected main, change credentials, publish a Space, or authorize a consequential action.

The control plane treats incomplete or non-schema Kimi output as a hold. It treats model prose as a proposal, not as a code or deployment receipt.

## Evolution rule

A leader study may propose an improvement only when the repository source, pinned dependencies, tests, runtime health, and promotion receipt all agree. The model can suggest the next patch; the repository’s tests and the human promotion gate decide whether it lands.
