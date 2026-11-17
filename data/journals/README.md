# Publishing a CinemaLens journal

1. Create a Markdown file in `data/journals/articles/`.
2. Add a cover image URL or a local static asset path.
3. Add an entry to `journals.json` with a unique `slug`, metadata, `cover`, and the Markdown filename in `article`.
4. Restart the FastAPI server if it is not running with reload. The entry will appear through `/api/journals`.

Markdown is returned as text only. The frontend must render it as plain, sanitised text; embedded HTML and scripts are never executed.
