"""Local image generation and edit smoke test: drives the bot's own `ImageGenerator.render`."""

import time
import asyncio
from pathlib import Path

from openai import OpenAI, AsyncOpenAI
from rich.console import Console

from discordbot.typings.llm import LLMConfig
from discordbot.typings.models import RuntimeModelCatalog
from discordbot.cogs.gen_reply.images import to_data_uri
from discordbot.cogs.gen_reply.prompts import IMAGE_REPLY_PROMPT, format_identity_model
from discordbot.cogs.gen_reply.generation import ImageGenerator

console = Console()
config = LLMConfig()

IMAGE_MODEL = RuntimeModelCatalog().image_model
MEDIA_REPLY_MODEL = RuntimeModelCatalog().fast_model


def gen_image(user_prompt: str, image_path: str | Path | None = None) -> None:
    """Runs the dev image generation or edit flow and writes the PNG result under ./data.

    The raw user request is sent straight to the image model (no prompt director), then the
    reply stage answers about the image as the bot would (production also feeds it history
    and the user's memory).

    Args:
        user_prompt (str): Prompt describing the image to generate or edit instruction.
        image_path (str | Path | None): Optional local image path to edit.

    Raises:
        ValueError: The image operation returned no results.
    """
    client = OpenAI(base_url=config.base_url, api_key=config.api_key)
    generator = ImageGenerator(
        client=AsyncOpenAI(base_url=config.base_url, api_key=config.api_key),
        image_model=IMAGE_MODEL,
    )

    start = time.time()
    image_bytes_list = None
    if image_path is not None:
        path = Path(image_path)
        image_bytes_list = [path.read_bytes()]
        console.print(f"[bold]Editing {path} with {IMAGE_MODEL.name}...[/bold]")
    else:
        console.print(f"[bold]Generating image with {IMAGE_MODEL.name}...[/bold]")
    rendered = asyncio.run(
        main=generator.render(
            prompt=user_prompt, end_user_id="image_dev", image_bytes_list=image_bytes_list
        )
    )
    image_bytes = rendered.data

    image_url = to_data_uri(data=image_bytes)
    reply_responses = client.responses.create(
        model=MEDIA_REPLY_MODEL.name,
        instructions=format_identity_model(
            system_prompt=IMAGE_REPLY_PROMPT, model_label=MEDIA_REPLY_MODEL.name
        ),
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            f"They asked: {user_prompt}\nThis is the image you just made for "
                            "them in response. Reply to them about it."
                        ),
                    },
                    {"type": "input_image", "image_url": image_url, "detail": "auto"},
                ],
            }
        ],
        reasoning=MEDIA_REPLY_MODEL.reasoning,
        service_tier="auto",
        extra_headers={"x-litellm-end-user-id": "image_dev"},
    )
    image_reply = (reply_responses.output_text or "").strip()

    model_name = IMAGE_MODEL.name
    if "/" in model_name:
        model_name = model_name.split("/")[-1]
    output_path = Path("./data") / (
        f"edited_{model_name}.png" if image_path is not None else f"{model_name}.png"
    )
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_bytes(data=image_bytes)

    end = time.time()
    console.print(f"[green]Saved to {output_path}[/green]")
    console.print(f"Reply: {image_reply}")
    console.print(f"\n{IMAGE_MODEL.name} on Litellm takes {end - start:.2f} seconds")


if __name__ == "__main__":
    gen_image(user_prompt="幫我畫山田小姐")
    # gen_image(user_prompt="幫我把這張圖改成像素風格", image_path="generated.png")
