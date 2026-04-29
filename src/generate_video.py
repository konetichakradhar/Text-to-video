import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

print("Torch:", torch.__version__, flush=True)
print("CUDA:", torch.cuda.is_available(), flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)

pipe = CogVideoXPipeline.from_pretrained(
    "THUDM/CogVideoX-2b",
    torch_dtype=torch.float16
)

# Low-VRAM settings
pipe.enable_sequential_cpu_offload()
pipe.enable_attention_slicing()

# IMPORTANT: Reduce VAE decode memory
# (Diffusers docs mention enable_tiling for CogVideoX memory savings)
try:
    pipe.enable_tiling()
    print("Enabled pipe tiling ✅", flush=True)
except Exception as e:
    print("pipe.enable_tiling() not available:", e, flush=True)

try:
    pipe.vae.enable_tiling()
    print("Enabled VAE tiling ✅", flush=True)
except Exception as e:
    print("vae.enable_tiling() not available:", e, flush=True)

# Some builds also support VAE slicing (if present, use it)
try:
    pipe.vae.enable_slicing()
    print("Enabled VAE slicing ✅", flush=True)
except Exception as e:
    print("vae.enable_slicing() not available:", e, flush=True)

prompt = "A detailed wooden toy ship with intricately carved masts and sails is seen gliding smoothly over a plush, blue carpet that mimics the waves of the sea. The ship's hull is painted a rich brown, with tiny windows. The carpet, soft and textured, provides a perfect backdrop, resembling an oceanic expanse. Surrounding the ship are various other toys and children's items, hinting at a playful environment. The scene captures the innocence and imagination of childhood, with the toy ship's journey symbolizing endless adventures in a whimsical, indoor setting."
print("Generating...", flush=True)
out = pipe(
    prompt=prompt,
    num_frames=60,            # smaller to fit decode
    guidance_scale=4.0,
    num_inference_steps=14,
    height=256,              # MUST be divisible by 16
    width=448                # MUST be divisible by 16
)

frames = out.frames[0]
export_to_video(frames, "cogvideox.mp4", fps=15)
print("Saved: cogvideox.mp4 ✅", flush=True)


#The camera follows behind a white vintage SUV with a black roof rack as it speeds up a steep dirt road surrounded by pine trees on a steep mountain slope, dust kicks up from it’s tires, the sunlight shines on the SUV as it speeds along the dirt road, casting a warm glow over the scene. The dirt road curves gently into the distance, with no other cars or vehicles in sight. The trees on either side of the road are redwoods, with patches of greenery scattered throughout. The car is seen from the rear following the curve with ease, making it seem as if it is on a rugged drive through the rugged terrain. The dirt road itself is surrounded by steep hills and mountains, with a clear blue sky above with wispy clouds.

#A detailed wooden toy ship with intricately carved masts and sails is seen gliding smoothly over a plush, blue carpet that mimics the waves of the sea. The ship's hull is painted a rich brown, with tiny windows. The carpet, soft and textured, provides a perfect backdrop, resembling an oceanic expanse. Surrounding the ship are various other toys and children's items, hinting at a playful environment. The scene captures the innocence and imagination of childhood, with the toy ship's journey symbolizing endless adventures in a whimsical, indoor setting.

#A street artist, clad in a worn-out denim jacket and a colorful bandana, stands before a vast concrete wall in the heart, holding a can of spray paint, spray-painting a colorful bird on a mottled wall.





















































#https://huggingface.co/zai-org/CogVideoX-2b?utm_source=chatgpt.com