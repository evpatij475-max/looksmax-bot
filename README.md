# APEX PSL — Telegram demo bot

This is a demo Telegram bot for technical image-quality checks and neutral face-landmark visualization.
It does not rate attractiveness, estimate PSL, or judge people.

## Included features

- Consent notice before photo processing.
- Main menu with two pages and arrow-button navigation.
- Manual modes: front, side, and three-quarter views.
- Face Map using MediaPipe Face Landmarker landmarks and mesh connections.
- Photo Battle comparing technical photo properties only.
- Demo credits and a temporary session profile.
- `/privacy`, `/delete_data`, and `/help` commands.
- User photos are processed in memory; the bot does not write uploaded photos to disk.

## Requirements

- Python 3.11
- A Telegram bot token stored in an environment variable named `BOT_TOKEN`.
- Internet access on first launch so the public MediaPipe model can be downloaded.

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

Set `BOT_TOKEN` as a secret environment variable, then run:

```bash
python main.py
```

Do not put the bot token in source code or commit it to GitHub. If a token was ever exposed, revoke it in BotFather and use a new one.

## Privacy notes

The bot keeps only temporary session state in memory. Uploaded photo bytes are not written to disk. The MediaPipe model file is downloaded to `models/`; it is a model asset, not a user photo. The original photo message remains in the Telegram chat unless the user deletes it there. `/delete_data` clears the bot's in-memory session state; it cannot erase Telegram's copy of a message.

## Important interface limitation

Regular Telegram bot messages cannot use custom CSS colors or true swipe gestures. The menu uses inline buttons and arrow navigation. A fully custom blue-purple interface with real horizontal swiping would require a Telegram Mini App.
