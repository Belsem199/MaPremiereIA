import torch
from diffusers import StableDiffusionPipeline

# Selection du modele preentraine
model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"

print("Chargement de notre IA...")

# Telechargement et chargement du modele
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
)

# Utilisation du GPU Apple
pipe = pipe.to("mps")

# Optimisation de la memoire
pipe.enable_attention_slicing()

# Description de notre image
prompt = input("Decris ton image : ")

print("Generation de l'image...")

# Generation de l'image
image = pipe(
    prompt,
    width=512,
    height=512,
    num_inference_steps=25,
    guidance_scale=7.5
).images[0]

# Enregistrement de l'image
image.save("premiere_image.png")

print("Image generee avec succes !")