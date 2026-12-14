# ICAFusion RGB

## Project Overview

ICAFusion RGB combines an aligned infrared image and a visible RGB image into a single full-resolution color image. In a nighttime road scene, infrared can reveal a pedestrian in shadow, while the visible image captures lane markings, signs, and color. The goal is to preserve both kinds of information in the fused image.

This project adapts [ICAFusion](https://doi.org/10.1109/TMM.2022.3228685) for direct RGB prediction on the [MSRS dataset](https://github.com/Linfeng-Tang/MSRS). The generator uses three paths to extract infrared, visible, and joint features. At three scales, interactive attention weighs the two modalities by feature channel and spatial location. Compensatory attention passes selected features to the decoder through skip connections, helping it recover fine details.

During training, two discriminators assess thermal intensity and visible appearance alongside luminance and chroma losses. At inference, the generator alone predicts all three RGB channels.

## Model Architecture

```mermaid
flowchart TB
    IR["Infrared image<br/>1 channel"] --> IE["Infrared encoder<br/>16, 32, 64 channels"]
    IR --> J["Joint path<br/>4-channel input"]
    VIS["Visible image<br/>3 RGB channels"] --> J
    VIS --> VE["Visible encoder<br/>16, 32, 64 channels"]

    IE --> IC["Compensatory attention<br/>Infrared features"]
    IE --> IA["Interactive attention<br/>Full, half, and quarter resolution"]
    J --> IA
    VE --> IA
    VE --> VC["Compensatory attention<br/>Visible features"]

    IC -->|Skip connections| DEC["Bottleneck and decoder<br/>384-channel fusion, then two upsampling stages"]
    IA -->|256 channels| DEC
    VC -->|Skip connections| DEC
    DEC --> OUT["3-channel convolution and Tanh<br/>Full-resolution fused RGB image"]

    OUT -.-> DIR["Infrared discriminator<br/>Real infrared vs. fused luminance"]
    OUT -.-> DVIS["Visible discriminator<br/>Real RGB vs. fused RGB"]

    classDef source fill:#fdf0de,stroke:#b77837,color:#4b301c
    classDef feature fill:#e5f3ef,stroke:#378274,color:#133e36
    classDef fusion fill:#e8effb,stroke:#557db2,color:#18365b
    classDef result fill:#164b48,stroke:#164b48,color:#ffffff
    classDef training fill:#f2edf8,stroke:#896bab,color:#412954
    class IR,VIS source
    class IE,VE,J,IC,VC feature
    class IA,DEC fusion
    class OUT result
    class DIR,DVIS training
```

*Solid arrows show the generator's forward pass. Dashed arrows show the two training-only branches.*
