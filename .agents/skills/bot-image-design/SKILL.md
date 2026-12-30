---
name: bot-image-design
description: >-
  Design and generate paired 1024x1024 avatar icons and 1024x576 profile banners for the 破貓 Discord bot from its bundled cat reference photo, save them under ./data/image_design/<model-name>/{icon,banner}/, and optionally back up and upload a chosen set to Discord via the bot REST API. Use when creating avatar or banner sets for 破貓 (including seasonal editions), resizing or reviewing designs in data/image_design/, or switching 破貓's live Discord avatar and banner.
---

# Bot Image Design

Create Discord avatar (`1024x1024`) and profile banner (`1024x576`) sets for `破貓` (`1134904996178182225`), present them for review, and optionally apply a selected set live on Discord. Leave the number of styles, themes, and seasonal motifs to the operator's prompt rather than imposing a fixed count or style list.

## About 破貓

- **Reference photo**: read [references/pocat.jpg](references/pocat.jpg) before drafting prompts. `破貓` is modeled on the operator's real female pure-white British Shorthair cat: plush snowy-white short fur, chubby round cheeks, upright ears with soft pink inner ears, large round warm golden-amber eyes, tiny pink nose, and her signature heather-gray plush hooded cloak topped with a yellow five-pointed star (with a yellow star side accent and cream chin tie).
- **Portray her as a real cat, not a bot or AI**: avoid tying designs to bot features/behaviors or overly AI, coding, sci-fi, holographic, or robotic motifs unless the operator explicitly asks for them. The operator wants people to forget `破貓` is an AI and experience her as a real cat, preferring real-world holidays, seasons, everyday life, and artistic scenes while keeping her breed, white coat, eyes, and hooded star-cloak silhouette recognizable.
- **Missing prerequisites**: if [references/pocat.jpg](references/pocat.jpg) is missing or the current runtime has no image-generation capability, stop and report the gap instead of inventing an unrelated cat or silently probing paid external APIs.

## Image Requirements

- **Sizes**: each style produces a paired `1024x1024` avatar (`icon`) and `1024x576` 16:9 profile banner (`banner`) unless the request asks for only one size. Normalize every saved file to those exact pixel dimensions with aspect-preserving resampling (never stretching) and verify pixel sizes after writing.
- **No text**: images must contain no text, letters, numbers, words, festive calligraphy (such as Lunar New Year couplets, red-envelope characters, or lantern writing), signage, artist seals, or watermarks. Visually inspect every generated image before accepting it and regenerate any image with stray text, anatomy defects, or off-model likeness.
- **Pose, expression, and scene interaction**: vary posture, camera angle, facial expression, and physical interaction with the scene across styles instead of repeating front-facing mugshots or stiff upright sitting poses from the reference photo. Draw from natural cat behavior: batting at a hanging tassel or blossom, peeking out of a basket or over a ledge, curling up asleep with paws tucked, stretching, sniffing a prop, tilting her head curiously, squinting happily in warm light, glancing back over her shoulder, or gazing upward in three-quarter profile.
- **Discord framing**:
    - `icon` (`1024x1024`): keep the main focal subject (her face, ears, hood star, and key action) inside the circular safe area so Discord's circular avatar crop does not clip them, without forcing a stiff front-facing passport-photo framing.
    - `banner` (`1024x576`): compose freely in 16:9 while keeping her face and primary action clear of the lower-left corner so Discord's bottom-left circular avatar overlay does not cover her.
- **Pacing**: generations may run in parallel where supported, keeping concurrency modest and backing off on capacity or rate-limit errors (`429` / `503`).

## Storage, Review, and Git Boundaries

- **Paths**: save accepted files to `./data/image_design/<model-name>/icon/<NN>_<style_slug>.<ext>` and `./data/image_design/<model-name>/banner/<NN>_<style_slug>.<ext>` (`.png` by default; `.jpeg` and `.jpg` are also fine), using a clean lowercase kebab-case `<model-name>` matching existing folders in `./data/image_design/`.
- **Keep existing designs**: never delete or overwrite previously saved images unless explicitly asked; when adding styles to an existing folder, continue numbering past the highest existing `<NN>_` prefix.
- **No git actions**: `./data/` is gitignored and generated images are never pushed to the repository. Do not branch, checkout, commit, or push when generating or saving images.
- **Unified gallery**: update `./data/image_design/gallery.html` every time new images are added (and update its `isLive` flag when switching Discord's live set). It is the single cross-model gallery for all folders under `./data/image_design/`: append new entries to its `<script id="gallery-data" type="application/json">` array using relative paths (`<model-name>/icon/...`, `<model-name>/banner/...`), add matching resized WebP `data:image/webp;base64,...` previews to `<script id="gallery-media" type="application/json">` (relative paths break in sandboxed IDE/agent HTML viewers), refresh its updated timestamp, preserve all existing models and entries, and do not create separate per-model `gallery.html` files.
- **Show results**: point the operator to `./data/image_design/gallery.html` (and, when the runtime only previews files under its artifact directory, also copy it there as a user-facing artifact).

## Optional Live Discord Upload

Apply images to Discord **only** when the operator explicitly asks. Never read `.env` or echo `DISCORD_BOT_TOKEN`; run all Discord REST requests inside `discordbot-bot-1` (where `./data` is mounted at `/app/data`) using the container's own `DISCORD_BOT_TOKEN`. If `discordbot-bot-1` is not running, stop and report rather than reading `.env` on the host.

1. **Back up first**: fetch `GET https://discord.com/api/v10/users/@me` and `GET https://discord.com/api/v10/applications/@me`, and save full-resolution (`?size=4096`) copies of any non-null live `avatar` (`/avatars/<id>/<hash>.png`), `banner` (`/banners/<id>/<hash>.png`), and `app_icon` (`/app-icons/<id>/<hash>.png`) plus their hashes in `metadata.json` under `./data/image_design/backup_<YYYY-MM-DD>/` (adding a suffix if an earlier different backup already exists for that date, and skipping if the current hashes are already backed up).
2. **Update bot profile**: send a single `PATCH https://discord.com/api/v10/users/@me` containing both `avatar` and `banner` (when updating both, to avoid user-edit rate limits) as base64 data URIs matching each file's MIME type (`image/png` or `image/jpeg`). Leave `/applications/@me` `icon` untouched unless explicitly requested (the operator keeps the original real cat photo there).
3. **Verify live CDN**: download the new `avatar` and `banner` CDN URLs (`https://cdn.discordapp.com/avatars/1134904996178182225/<hash>.png?size=4096` and `/banners/...`) from the returned hashes, confirm their dimensions and visual content match, and update `isLive` in `./data/image_design/gallery.html` to reflect the newly active set.
