# FloraAI - Intelligent Multimodal Flower Assistant

## Dataset scope

The team selected 12 Oxford Flowers 102 classes for classification. Original Oxford class IDs are retained, and `src/dataset_config.py` maps them to model labels from 0 to 11.

The reviewed classifier manifest at `results/metrics/selected12_reviewed_manifest.csv` contains 120 training images, 120 validation images and 832 test images. The generative model uses the full Oxford Flowers 102 training split, with the official validation split kept separate.

## Current progress

- EDA and selected-class duplicate review are documented in `notebooks/01_EDA.ipynb`.
- Four traditional classifiers are compared in `notebooks/02_Traditional_ML.ipynb`. Random forest was selected using validation macro F1.
- EfficientNet-B0 transfer learning is complete in `notebooks/03_Deep_Learning.ipynb`. On the reviewed test set it reached 96.5% accuracy and 96.6% macro F1. The random-forest baseline reached 58.4% accuracy and 59.5% macro F1 on the same images.
- The earlier from-scratch CNN trial is preserved in `notebooks/03_Scratch_CNN_Trial.ipynb` with its own metrics.
- An initial 64x64 CPU class-conditional VAE is implemented in `src/image_generator.py` and `notebooks/04_Image_Generation.ipynb`. It conditions on all 102 flower classes. The notebook removes exact train copies of validation/test images, saves a review set, and evaluates classifier recognition only for the selected 12 classes. These are generated-image recognition rates, not visual-realism scores. The first CPU run was interrupted before the checkpoint and generated-image evaluation were saved; rerun the notebook to complete them.
- `app.py` contains a local Gradio generation demo. Run the VAE notebook first to create its checkpoint. The demo displays both classifiers only for the 12 supported classes.

The EfficientNet run used the locally downloaded official checkpoint at `models/deep_learning/torch_cache/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`. Torchvision checks its hash when loading it. Only the 12-class dropout and linear head is trained.

## Remaining project stages

1. Run and review the conditional VAE experiment, then record visual plausibility and classifier recognition results.
2. RAG with local Ollama in `notebooks/05_RAG_Evaluation.ipynb`.
3. LangChain orchestration and the complete Gradio application in `app.py`.

Record experiment settings and explain model decisions in the report. Keep validation for model choices and reserve the reviewed held-out classifier test split for final classifier evaluation.
