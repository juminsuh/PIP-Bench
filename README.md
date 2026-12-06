# ⚙️ PIP-Bench: Benchmarking Identity Preservation and Prompt Alignment with Explainable MLLM Evaluation

**[paper](./assets/paper.pdf)**

## 🚀 Overview

While personalized image generation has seen rapid advancement, the field still lacks a standardized and reliable evaluation framework for its two core axes: **Identity (ID) Preservation** and **Text Alignment.** Current metrics often fail to capture the nuances of human-centric generation. To bridge this gap, our research identifies the limitations of existing benchmarks and proposes a more robust, explainable evaluation protocol.

## ✨ Key Contributions
### 1. Systematic Analysis of Existing Metrics
We conduct a deep dive into widely used ID and text-alignment metrics, identifying failure modes of existing metrics in evaluating personalized human image generation. We selected 13 identities from [VGGFACE2](https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/):

- Factor Sensitivity: Vulnerability to changes in pose, lighting, or background.
- Semantic/Demographic Grouping: Group identities based on semantic/demographic biases rather than discriminate identities based on facial features. 
- Lack of Explainability: Quantitative scores that fail to provide "why" a model failed.

### 2. PIP-Bench (Preservation of Identity and Prompt Benchmark)
 We rigorously selected images from [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), considering gender, ethnicity, and age.
 
- Curated Identities: A high-quality set of diverse identities for rigorous testing.
- Structured Multi-Factor Prompts: Includes a hierarchy of Single, Double, and Triple-factor prompts to evaluate how models handle increasing prompt complexity.

 <p align="center"><img src="./assets/stat.png" width="500" height="500"></p>

### 3. Rubric-Guided MLLM Evaluator
We introduce an MLLM-based Evaluator designed for transparent and diagnostic assessment:

- Normalized Scoring: Outputs standardized ID and text-alignment scores guided by a structured rubric.
- Explainable Failure Analysis: Beyond simple scores, it utilizes Multiple Choice Questions (MCQ) to diagnose specific reasons for alignment or identity loss.

### 4. Results
We evaluated six representative models (i.e., IP-Adapter, FastComposer, FlashFace, InstantID, ConsistentID, Gemini 2.5-Flash) with PIP-Bench.

- For most diffusion-based models, as prompt difficulty increases, ID preservation is relatively stable while text alignment drops. It indicates that satisfying multiple constraints simultaneously becomes hard under higher compositionality. For example, ConsistentID achieves the strongest identity preservation under varying prompt difficulty while yielding the lowest prompt alignment performance. 
- Gemini 2.5-Flash attains the highest prompt alignment, but its identity score drops as prompt difficulty increases.
  <p align="center"><img src="./assets/table.png" width="800" height="600"></p>
  
- Beyond scalar scores, MCQ outputs enable interpretable diagnosis of what failed: coarse/fine identity checks separate global resemblance from subtle feature drift and factor-wise text checkes pinpoint which prompt elements are missing or incorrect. 

 <p align="center"><img src="./assets/fig.png" width="400" height="600"></p>


## 🔥 Evaluation

You can access the [images](./PIP-Bench) and [prompts](./prompts.json) for PIP-Bench.
You can evaluate the models' ID preservation and text alignment performace with running files in the `mllm_evaluator` folder. 

> **Note:** Before running any evaluation code, update the image and text prompt input paths to your local paths.

### ID Preservation
After you generate images with our PIP-Bench, you should crop both reference and generated faces using [this code](./preprocess/yolov8.py) before running MLLM evaluation. 
- **Scoring:** `python mllm_evaluator/score/type1.py`
- **Coarse-grained MCQ:** `python mllm_evaluator/mcq/type1_coarse.py`
- **Fine-grained MCQ:** `python mllm_evaluator/mcq/type1_fine.py`

### Text Alignment
- **Scoring:** `python mllm_evaluator/score/type2.py`
- **MCQ:** `python mllm_evaluator/mcq/type2.py`
