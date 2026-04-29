# CogVideoX Text-to-Video System

This project demonstrates text-to-video generation using the CogVideoX-2B diffusion model.

The system converts a text prompt into video frames using a transformer diffusion model and decodes frames through a VAE decoder.

The generated frames are compiled into a video using ImageIO.

Memory optimization techniques such as attention slicing, VAE slicing, and CPU offloading are used to allow the model to run on limited VRAM systems.