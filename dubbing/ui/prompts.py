"""Guide terminal users through the normal dubbing options."""

from rich.prompt import Confirm, Prompt

from dubbing.core.storage import local
from dubbing.media.ingest import video_id


def guide(args, console, output_path):
    console.print("Video dubbing", style="bold cyan")
    while True:
        url = Prompt.ask("YouTube URL", console=console).strip()
        try:
            key = video_id(url)
        except ValueError as error:
            console.print(str(error))
        else:
            args.url = url
            break

    if args.output is None:
        while True:
            name = Prompt.ask(
                "Output file", default=f"{key}-dub.mp4", console=console
            ).strip()
            try:
                output_path(name, args.overwrite)
            except (ValueError, FileExistsError) as error:
                console.print(str(error))
            else:
                args.output = name
                break

    if args.translator == "whisper" and not args.fast:
        mode = Prompt.ask(
            "Workflow (fast uses one Whisper pass, review keeps a native transcript)",
            choices=["fast", "review"],
            default="review" if args.model == "large-v3-turbo" else "fast",
            console=console,
        )
        args.fast = mode == "fast"
    if not args.resume and local(f"jobs/{key}/latest.json").is_file():
        args.resume = Confirm.ask(
            "Reuse saved work where compatible?", default=True, console=console
        )
