import torch
import gradio as gr
import random

from pathlib import Path
from datetime import datetime
from diffusers import StableDiffusionPipeline

# Chargement du modele
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
)

pipe = pipe.to("mps")
pipe.enable_attention_slicing()

# Dossier des images generees
Path("images").mkdir(exist_ok=True)

# Fonction de generation
def generer(prompt, negative, steps, guidance, seed):

    if int(seed) == -1:
        seed = random.randint(0, 2147483647)

    generator = torch.Generator("cpu").manual_seed(int(seed))

    image = pipe(
        prompt=prompt,
        negative_prompt=negative,
        width=512,
        height=512,
        num_inference_steps=int(steps),
        guidance_scale=guidance,
        generator=generator
    ).images[0]

    # Sauvegarde automatique
    date = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image.save(f"images/{date}.png")

    return image, int(seed)

# Interface graphique
demo = gr.Interface(
    fn=generer,
    inputs=[
        gr.Textbox(label="Prompt"),
        gr.Textbox(
            label="Negative Prompt",
            value="blurry, low quality, distorted"
        ),
        gr.Slider(10, 60, value=35, step=1,
                  label="Etapes"),
        gr.Slider(1, 15, value=7.5, step=0.5,
                  label="Guidance Scale"),
        gr.Number(value=-1, precision=0, label="Seed")
    ],
    outputs=[
        gr.Image(label="Image generee"),
        gr.Number(label="Seed utilisee")
    ],
    title="MaPremiereIA Studio V3",
    submit_btn="Generer"
)

demo.launch(share=False, server_name="127.0.0.1")