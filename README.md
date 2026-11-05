# Lesion tracking with a frozen nnFoundation encoder

## Prerequisites

### 1. Python and PyTorch

|         | version    |
| ------- | ---------- |
| Python  | 3.12       |
| PyTorch | 2.8.0      |
| GPU     | Tesla V100 |

PyTorch and Python need to be updated since TotalSegmentator user newer versions.

```bash
pip install --user torch==2.8.0
pip install --user dynamic_network_architectures nibabel numpy scipy pandas matplotlib tqdm huggingface_hub
```

### 2. nnFoundationCNN encoder

```bash
hf download MIC-DKFZ/nnFoundationCNN checkpoint_final.pth \
    --local-dir /gpfs/helios/home/lihhats/longitudinal_ct_project/nnFoundationCNN
```

Then set the path in `lesion_tracking/config.py`:

```python
CKPT_PATH = PROJECT / "nnFoundationCNN" / "checkpoint_final.pth"
```

### 3. TotalSegmentator

TotalSegmentator is run as a separate program:

```bash
which TotalSegmentator        #/.local/bin/TotalSegmentator
```

Then set that path in `lesion_tracking/config.py`:

```python
TOTALSEG_CMD = Path("/gpfs/helios/home/lihhats/.local/bin/TotalSegmentator")
```

```mermaid
flowchart LR
    BL["Baseline CT<br/>+ lesion centre"]
    FU["Follow-up CT"]

    TS["TotalSegmentator<br/>(organs)"]
    SP["Landmark registration<br/>→ start point"]

    CROP["Crops around<br/>lesion & start point"]
    NORM["Normalise"]
    ENC["nnFoundation encoder<br/>(frozen)"]
    MATCH["Template matching"]
    HEAD["Heatmap head<br/>(trained)"]
    OUT["Lesion centre<br/>in follow-up"]

    BL --> TS
    FU --> TS
    TS --> SP
    BL --> CROP
    FU --> CROP
    SP --> CROP
    CROP --> NORM --> ENC --> MATCH --> HEAD --> OUT

    classDef input fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4d
    classDef stage1 fill:#ffedd5,stroke:#c2410c,color:#431407
    classDef prep fill:#dcfce7,stroke:#15803d,color:#052e16
    classDef frozen fill:#ede9fe,stroke:#6d28d9,color:#2e1065
    classDef nolearn fill:#fef9c3,stroke:#a16207,color:#422006
    classDef trained fill:#fee2e2,stroke:#b91c1c,color:#450a0a
    classDef output fill:#bbf7d0,stroke:#166534,color:#052e16,stroke-width:3px

    class BL,FU input
    class TS,SP stage1
    class CROP,NORM prep
    class ENC frozen
    class MATCH nolearn
    class HEAD trained
    class OUT output
```
