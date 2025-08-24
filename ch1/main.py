from __future__ import annotations

import torch
from diffusers import StableDiffusionPipeline


def main() -> None:
    model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
    ).to("cuda")

    text = "a photograph of an astronaut riding a horse"

    output = pipe(text)
    print(pipe)


if __name__ == "__main__":
    main()
