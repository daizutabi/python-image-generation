import marimo

__generated_with = "0.15.0"
app = marimo.App(width="medium")

with app.setup:
    import torch
    from diffusers import StableDiffusionPipeline


@app.cell
def _():
    model_id= "stable-diffusion-v1-5/stable-diffusion-v1-5"
    return (model_id,)


@app.cell
def _(model_id):
    pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
    ).to("cuda")

    return (pipe,)


@app.cell
def _():
    text = "a photograph of an astronaut riding a horse"
    return (text,)


@app.cell
def _(pipe, text):
    output = pipe(text)
    return (output,)


@app.cell
def _(output):
    output.images[0]
    return


@app.cell
def _():
    1
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
