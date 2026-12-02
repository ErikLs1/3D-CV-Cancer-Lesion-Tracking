# Lesion tracking pipeline

## Schema

```mermaid
flowchart TB
    BL["Baseline CT"]
    CLICK["Click on the lesion"]
    FU["Follow-up CT"]

    TS["TotalSegmentator<br/>organ landmarks"]
    UGI["uniGradICON<br/>start point"]

    BLC["Baseline crop<br/>around the click"]
    FUC["Follow-up crop<br/>around the start point"]

    ENC1["Encoder"]
    ENC2["Encoder"]
    DET["Lesion detector"]

    COMB["Combine<br/>template matching + fusion<br/>+ distance to start point"]
    HEAD["Heatmap head"]
    OUT(["Lesion centre in the follow-up"])

    BL --> TS
    FU --> TS
    CLICK --> TS
    TS --> UGI

    BL --> BLC
    CLICK --> BLC
    UGI --> FUC
    FU --> FUC
    UGI ~~~ BLC

    BLC --> ENC1
    FUC --> ENC2
    FUC --> DET

    ENC1 --> COMB
    ENC2 --> COMB
    DET --> COMB
    COMB --> HEAD --> OUT

    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef startpt fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef crop fill:#fef9c3,stroke:#ca8a04,color:#713f12
    classDef frozen fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef trained fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef output fill:#fce7f3,stroke:#db2777,color:#831843

    class BL,CLICK,FU input
    class TS,UGI startpt
    class BLC,FUC crop
    class ENC1,ENC2 frozen
    class DET,COMB,HEAD trained
    class OUT output
```

## Steps

- **TotalSegmentator** - gives us organ masks with organ labels in both scans. The organ centres are the landmarks used
  to compare the two scans, and the host organ of a lesion is looked up in these masks.

- **Landmark registration** - compares where the organ centres are in both scans and moves the lesion the same way.
  It gives a rough first guess for every lesion.

- **Host organ shift** - if the lesion sits in an organ, it moves exactly as much as that organ's centre moved.
  This is needed because organs move on their own between scans, for example because of breathing, a differently filled
  stomach, or a different patient position.

- **Deformable registration (uniGradICON)** - a pretrained deformable registration network. A 192 mm cube around the click
  in the baseline and a 192 mm cube around the landmark point in the follow-up are registered and the click is moved
  through the deformation. It also follows non-rigid movement (breathing lungs, liver), and it can correct larger errors.
  This is the start point the model uses. If it fails, the landmark point is used instead.

- **Crops and normalisation** - now that we have a start point, we cut a box around the lesion in the baseline and a
  box around the start point in the follow-up, and normalise the CT values. This tells the model: the lesion is probably
  somewhere in this box. It is not certain, so during training the box is shifted randomly (up to 16 mm), so the model
  learns not to trust the start point blindly.

- **Encoder (nnFoundation)** - a large pretrained network, that turns both crops into
  feature maps at several resolutions describing what the tissue looks like. It is one encoder with the same weights, used
  once for the baseline crop and once for the follow-up crop.

- **Lesion detector** - a U-Net (started from the nnFoundation weights, then fully trained on the training patients'
  follow-up lesion masks) that marks every lesion in the follow-up crop, from the CT only. It answers the question:
  where are lesions at all? Its map is one more input of the heatmap head.

- **Template matching** - slides the features of the baseline lesion and its surroundings over the follow-up features
  and gives a "looks like our lesion" score at every position. It answers the question: where in the follow-up does it
  look like the baseline lesion? The score is higher where it looks similar and lower elsewhere.

- **Feature fusion and distance channel** - combines the clues for every position: the follow-up features (what is there),
  the similarity map from matching (how much it looks like our lesion), the distance to the start point
  (where the registration expects it) and the detector map (is there a lesion at all). It answers the question:
  what do all the clues together say about each position? Matching produces one clue, fusion combines all clues.

- **Heatmap head** - turns the combined clues into one heatmap of where the lesion centre
  is likely to be. It is trained with a Gaussian target (sigma 2 mm) cut to the follow-up lesion mask, so the peak
  learns to sit inside the lesion. The highest peak, refined by the weighted mean of its 3³ neighbourhood, is the final prediction. |
