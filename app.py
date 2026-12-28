"""Local Gradio demo for the class-conditional flower VAE."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import gradio as gr
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_config import (  # noqa: E402
    CLASS_ID_TO_LABEL,
    LABEL_TO_CLASS_ID,
    LABEL_TO_NAME,
    SELECTED_CLASS_IDS,
)
from deep_learning import (  # noqa: E402
    EfficientNetB0Classifier,
    image_to_tensor as efficientnet_image_to_tensor,
)
from image_generator import ConditionalVAE, sample_cvae  # noqa: E402


DEVICE = torch.device("cpu")
MODEL_DIR = ROOT / "models" / "image_generation"
GENERATOR_CHECKPOINT = MODEL_DIR / "cvae_102.pt"
GENERATOR_CONFIG = MODEL_DIR / "cvae_102_config.json"
TRADITIONAL_INFERENCE = ROOT / "src" / "traditional_inference.py"
CLASS_NAMES_PATH = ROOT / "notebooks" / "flower_names.csv"
EFFICIENTNET_MODEL_PATH = (
    ROOT / "models" / "deep_learning" / "efficientnet_b0_transfer.pt"
)
EFFICIENTNET_CONFIG_PATH = ROOT / "models" / "deep_learning" / "model_config.json"

if not GENERATOR_CHECKPOINT.exists() or not GENERATOR_CONFIG.exists():
    raise FileNotFoundError(
        "Train the cVAE in notebooks/04_Image_Generation.ipynb first. "
        f"Expected {GENERATOR_CHECKPOINT}."
    )

class_names_frame = pd.read_csv(CLASS_NAMES_PATH).sort_values("class_id")
CLASS_ID_TO_NAME = {
    int(row.class_id): str(row.flower)
    for row in class_names_frame.itertuples(index=False)
}
CLASS_CHOICES = [
    f"{class_id:03d} | {CLASS_ID_TO_NAME[class_id]}"
    for class_id in CLASS_ID_TO_NAME
]

generator_config = json.loads(GENERATOR_CONFIG.read_text(encoding="utf-8"))
generator = ConditionalVAE(
    num_classes=int(generator_config["num_classes"]),
    latent_dim=int(generator_config["latent_dim"]),
    embedding_dim=int(generator_config["embedding_dim"]),
).to(DEVICE)
generator_checkpoint = torch.load(
    GENERATOR_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True,
)
generator.load_state_dict(generator_checkpoint["model_state_dict"])
generator.eval()

efficientnet_config = json.loads(
    EFFICIENTNET_CONFIG_PATH.read_text(encoding="utf-8")
)
efficientnet_checkpoint = torch.load(
    EFFICIENTNET_MODEL_PATH,
    map_location=DEVICE,
    weights_only=True,
)
efficientnet_model = EfficientNetB0Classifier(
    num_classes=12,
    dropout=float(efficientnet_config["selected_dropout"]),
    pretrained=False,
).to(DEVICE)
efficientnet_model.load_state_dict(efficientnet_checkpoint["state_dict"])
efficientnet_model.eval()


def _classifier_report(image, intended_class_id):
    if intended_class_id not in SELECTED_CLASS_IDS:
        return (
            "The image was generated successfully. Classifier results are "
            "omitted because the trained classifiers support only the "
            "project's selected 12 classes."
        )

    intended_label = CLASS_ID_TO_LABEL[intended_class_id]
    with tempfile.TemporaryDirectory() as temporary_directory:
        image_path = Path(temporary_directory) / "generated_flower.png"
        image.save(image_path)
        traditional_run = subprocess.run(
            [
                sys.executable,
                str(TRADITIONAL_INFERENCE),
                "--image",
                str(image_path),
                "--class-id",
                str(intended_class_id),
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    traditional_result = json.loads(traditional_run.stdout)
    traditional_class_id = LABEL_TO_CLASS_ID[traditional_label]

    with torch.inference_mode():
        tensor = efficientnet_image_to_tensor(image).unsqueeze(0).to(DEVICE)
        efficientnet_probabilities = torch.softmax(
            efficientnet_model(tensor),
            dim=1,
        )[0].cpu().numpy()
    efficientnet_label = int(np.argmax(efficientnet_probabilities))
    efficientnet_class_id = LABEL_TO_CLASS_ID[efficientnet_label]

    return (
        f"**Condition:** {intended_class_id} — "
        f"{CLASS_ID_TO_NAME[intended_class_id]}  \n"
        f"**Random forest:** {traditional_result['random_forest_prediction']} "
        f"({traditional_result['random_forest_confidence']:.1%}); "
        f"intended-class probability "
        f"{traditional_result['random_forest_condition_probability']:.1%}; "
        f"match: {traditional_result['random_forest_matches_condition']}  \n"
        f"**EfficientNet-B0:** {LABEL_TO_NAME[efficientnet_label]} "
        f"({efficientnet_probabilities[efficientnet_label]:.1%}); "
        f"intended-class probability "
        f"{efficientnet_probabilities[intended_label]:.1%}; "
        f"match: {efficientnet_class_id == intended_class_id}  \n\n"
        "Classifier agreement is not a measure of visual realism."
    )


def generate_flower(class_choice, seed):
    if not class_choice:
        raise gr.Error("Choose a flower class first.")
    class_id = int(str(class_choice).split("|", maxsplit=1)[0].strip())
    image = sample_cvae(
        generator,
        class_indices=[class_id - 1],
        seed=int(seed or 42),
    )[0]
    report = _classifier_report(image, class_id)
    return image, report


with gr.Blocks(title="FloraAI Class-Conditional VAE") as demo:
    gr.Markdown(
        "# FloraAI: local flower generation\n"
        "Choose one of the 102 Oxford flower classes. The CPU cVAE generates "
        "a 64×64 image locally. Classifier comparison is available for the "
        "12 classes used to train the classifiers."
    )
    with gr.Row():
        class_choice = gr.Dropdown(
            choices=CLASS_CHOICES,
            value=CLASS_CHOICES[0],
            label="Flower class condition",
            interactive=True,
        )
        seed = gr.Number(
            value=42,
            minimum=0,
            maximum=2**31 - 1,
            precision=0,
            label="Random seed",
        )
        generate_button = gr.Button("Generate flower", variant="primary")
    generated_image = gr.Image(type="pil", label="Generated 64×64 image")
    classifier_output = gr.Markdown()
    generate_button.click(
        fn=generate_flower,
        inputs=[class_choice, seed],
        outputs=[generated_image, classifier_output],
    )


if __name__ == "__main__":
    demo.launch()
