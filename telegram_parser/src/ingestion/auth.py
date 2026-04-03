"""
First-time Telethon authentication.

    cd telegram_parser
    uv run python -m src.ingestion.auth
"""
import asyncio
import os
import sys

from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError

# Load .env from project root (one level up from telegram_parser/)
for env_path in [".env", "../.env"]:
    if os.path.exists(env_path):
        load_dotenv(env_path)
        break


async def main() -> None:
    api_id = os.environ.get("TELEGRAM_API_ID")
    api_hash = os.environ.get("TELEGRAM_API_HASH")
    phone = os.environ.get("TELEGRAM_PHONE", "")
    session_name = os.environ.get("TELETHON_SESSION_NAME", "tgparser")
    session_path = f"sessions/{session_name}"

    if not api_id or not api_hash:
        print("Error: TELEGRAM_API_ID and TELEGRAM_API_HASH must be set in .env")
        sys.exit(1)

    print(f"Creating Telegram session: {session_path}.session")
    client = TelegramClient(session_path, int(api_id), api_hash)
    await client.connect()

    if not await client.is_user_authorized():
        if not phone:
            phone = input("Enter your phone number (with country code): ")
        await client.send_code_request(phone)
        code = input("Enter the code you received: ")
        try:
            await client.sign_in(phone, code)
        except SessionPasswordNeededError:
            password = input("Two-factor authentication password: ")
            await client.sign_in(password=password)

    me = await client.get_me()
    print(f"\nAuthenticated as: {me.first_name} (@{me.username})")
    print(f"Session saved to: {session_path}.session")
    await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
