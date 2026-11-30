# Healthcare Data Quality AI

**Evidence-grounded, human-governed data cleaning for scientific and biomedical research.**

A local-first, multi-agent application that investigates CSV datasets, proposes transparent corrections, learns from reviewer decisions, and produces verified cleaned copies with an audit trail. Gemma provides reasoning; Python enforces evidence, authorization and data integrity.

<p align="center">
  <img src="assets/readme-dashboard.png" alt="Healthcare Data Quality AI Streamlit dashboard showing CSV upload, saved files, skills and memory, and live status cards for Agents A, B and C" width="100%">
</p>

<p align="center"><strong>Python · Streamlit · Gemma 4 12B · vLLM · Human-in-the-loop</strong></p>

[Workflow](#workflow) · [Agent architecture](#agent-architecture) · [Quick start](#quick-start) · [Safety and limitations](#safety-and-limitations)

## Workflow

```mermaid
flowchart TD
    U["1 · Upload CSV and identify reviewer"] --> Q["2 · Deterministic QC + Agent A investigation"]
    Q --> R["3 · Agent B: retrieve memory, assess and rank options"]
    R --> V{"Current options verified?"}
    V -->|No| RCV["Recover or report unresolved finding"]
    RCV --> R
    V -->|Yes| H["4 · Review exact Location / Before / After"]
    H --> D{"Human decision"}
    D -->|Discuss| C["Agent C: refine proposal"]
    C --> R
    D -->|Authorize exact action| S["Validate and stage approved change"]
    D -->|Mark reviewed| N["Record no-change or verified resolution"]
    S --> M["Record decision and provenance"]
    N --> M
    M --> F{"All required reviews complete?"}
    F -->|No| R
    F -->|Yes| G["5 · Independent replay + final Gemma review"]
    G --> P{"Release checks pass?"}
    P -->|No| B["Block export; resolve discrepancies"]
    P -->|Yes| E["6 · Download cleaned data + audit"]
    classDef action fill:#164e63,color:#ffffff,stroke:#0891b2;
    classDef gate fill:#78350f,color:#ffffff,stroke:#d97706;
    classDef success fill:#14532d,color:#ffffff,stroke:#22c55e;
    classDef blocked fill:#7f1d1d,color:#ffffff,stroke:#ef4444;
    class Q,R,C,S,G action;
    class V,D,F,P gate;
    class E success;
    class B,RCV blocked;
```

| Step | What the reviewer sees |
| --- | --- |
| **1. Upload** | Dataset preview, dimensions, column names and named reviewer. Original data is preserved. |
| **2. Investigate** | Structural and domain-specific QC findings, evidence and live agent progress. |
| **3. Compare options** | Ranked, evidence-grounded alternatives with exact affected locations and Before → After previews. |
| **4. Decide** | Approve a specific action, discuss another idea, or mark reviewed without a new edit. |
| **5. Verify** | Reconstruct approved changes, reconcile dependent findings, and check the final dataset. |
| **6. Export** | Download a verified cleaned copy and reviewer-oriented audit. |

## Agent architecture

```mermaid
flowchart LR
    UI["Streamlit review workspace"] <--> O["Python agent orchestration"]
    O <--> A["Agent A · Investigation"]
    O <--> B["Agent B · Recommendations"]
    O <--> C["Agent C · Interactive review"]
    A <--> L["Gemma 4 12B · vLLM"]
    B <--> L
    C <--> L
    A --> T["Registered QC tools / isolated exploration"]
    B <--> M["Decision memory + reusable skills"]
    C <--> M
    O --> V["Deterministic validation and approval ledger"]
    V --> E["Verified export"]
    classDef agent fill:#164e63,color:#ffffff,stroke:#0891b2;
    classDef model fill:#581c87,color:#ffffff,stroke:#a855f7;
    classDef integrity fill:#14532d,color:#ffffff,stroke:#22c55e;
    class A,B,C agent;
    class L model;
    class V,E integrity;
```

| Agent | Responsibility |
| --- | --- |
| **A — Investigation** | Read-only evidence collection, deterministic checks and bounded exploratory analysis. |
| **B — Recommendation** | Memory-first retrieval, candidate synthesis, model assessment and ranked exact actions. |
| **C — Interactive review** | Contextual discussion, alternative preparation and cross-finding reconciliation. |

Three asynchronous logical agents share one inference server. Background work can run concurrently, while findings are released in order and stale recommendations are invalidated after relevant changes. **Only the named human reviewer authorizes a data-changing action.**

## Core capabilities

- **Data-quality checks:** missing, negative and fractional counts; repeated headers and taxon labels; inconsistent taxonomy ranks, separators and naming formats; structural and column-level profiling.
- **Evidence-grounded recommendations:** exact source coordinates, current values, comparison statistics and verifiable proposed changes.
- **Persistent memory and skills:** retrieve relevant past decisions and methods, rank eligible alternatives by approval history, and reassess them against the current dataset. This is case-based learning, not model-weight training.
- **Human-controlled remediation:** apply only supported, explicitly approved actions to a staged copy; preserve original source data and approval lineage.
- **Verified release:** default Excel workbook with cleaned values, approved formatting, review overview, audit trail, source-to-final checks and verification. CSV and complete review ZIP are alternative exports; CSV does not preserve formatting.

## Quick start

### 1. Start the inference server

Use an existing Linux/WSL NVIDIA GPU environment with Python 3.12, vLLM and the compatible local Gemma checkpoint. The model can run on the same computer or a separate authorized LAN host.

From the configured GPU environment:

```bash
vllm serve /path/to/gemma-4-12b \
  --served-model-name gemma4-12b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 12288 --max-num-seqs 3 \
  --gpu-memory-utilization 0.90 --kv-cache-dtype bfloat16 \
  --model-impl vllm --no-async-scheduling --language-model-only
```

Replace the checkpoint path. For remote inference, use the appropriate LAN/WSL binding and restrict ingress to authorized clients; never expose this development API publicly. Hardware-specific setup and recovery are documented in the [backend engineering README](https://github.com/XavierHuangWF/healthcare-data-quality-llm/tree/backend).

### 2. Prepare the application

Use the `main` source tree or copy the complete project folder from a USB drive to local storage. GitHub access is not required for a copied deployment. Keep `app.py`, `src/`, `scripts/`, `assets/`, `tools/` and the authorized contents of the other project folders together. Do not transfer another computer's virtual environment, credentials or unauthorized data/memory.

Open a Linux/WSL or macOS terminal in the project folder. With Python 3.12 installed:

```bash
python3.12 -m venv .venv-client
source .venv-client/bin/activate
python -m pip install --upgrade pip
python -m pip install streamlit pandas numpy jsonschema openpyxl requests scipy scikit-learn
python -m pip check
```

This is a client dependency starting point, not a validated lockfile. Do not install NVIDIA/CUDA/vLLM server dependencies on a MacBook that only uses remote inference. Native macOS cannot provide the Linux Bubblewrap sandbox; use Linux/WSL for the full isolated exploration workflow.

### 3. Connect and launch

In `src/healthcare_data_quality/services/llm_client.py`, set the model endpoint to the actual authorized inference server (loopback example below):

```python
MODEL_URL = "http://127.0.0.1:8000/v1/chat/completions"
HEALTH_URL = "http://127.0.0.1:8000/health"
MODEL_NAME = "gemma4-12b"
```

For a separate GPU host, replace `127.0.0.1` in **both model URLs** and the connectivity test below with its LAN IP. Do not change the Streamlit loopback binding.

```bash
curl -fsS --connect-timeout 5 --max-time 10 http://127.0.0.1:8000/v1/models
```

Confirm that the response advertises `gemma4-12b`, then launch:

```bash
export HDQ_LLM_MAX_ACTIVE=3
PYTHONPATH=src:scripts python -m streamlit run app.py \
  --server.address 127.0.0.1 --server.port 8501 \
  --browser.gatherUsageStats false
```

Open **http://127.0.0.1:8501** in your browser. Upload a synthetic CSV to begin. Keep the GPU inference server running. For subsequent sessions, activate the same environment and rerun the launch command.

## Safety and limitations

**Research prototype — not clinically validated or a HIPAA compliance guarantee.**

- Original uploads are never overwritten. Model-generated proposals, retrieved memory and source text do not grant execution authority.
- Unverified, unsupported or stale proposals must remain blocked. Export requires deterministic replay, final model assessment and artifact verification under the documented operating contract.
- Model agreement and technical verification do not establish scientific validity. Unresolved findings and incomplete investigation coverage must remain visible.
- Local inference avoids a hosted LLM API in the documented setup, but remote LAN inference transmits prompts and responses. The development HTTP connection is unencrypted and not sufficient for sensitive patient data. Use synthetic fixtures; do not bypass sandbox controls.
- Full integration, platform compatibility and release behavior require validation against the exact deployed source snapshot.

## Repository

| Path | Purpose |
| --- | --- |
| `app.py`, `assets/` | Streamlit interface and visual assets |
| `src/healthcare_data_quality/` | Agent harness, QC, inference, memory, validation and export |
| `scripts/`, `tests/`, `tools/` | Launchers, regression tests and development utilities |
| `data/`, `memory/`, `skills/` | Local runtime artifacts, case history and reusable methods; keep private data out of Git |

This README is the **`main` branch product and workflow guide**. Detailed implementation contracts, benchmarks, regression commands and machine-specific deployment notes belong in the separate [`backend` README](https://github.com/XavierHuangWF/healthcare-data-quality-llm/tree/backend).
