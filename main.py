"""Start the web app: python main.py"""

import argparse
import secrets
from dataclasses import replace

import uvicorn
from dotenv import load_dotenv

from app.api import create_api
from app.config import Settings
from app.store import Store


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer support assistant")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    load_dotenv()
    settings = Settings()
    if not settings.supervisor_key:
        settings = replace(settings, supervisor_key=secrets.token_urlsafe(9))
        print(f"\nSupervisor key for this run: {settings.supervisor_key}")
    print(f"Customer chat:    http://localhost:{args.port}/")
    print(f"Supervisor desk:  http://localhost:{args.port}/supervisor\n")
    uvicorn.run(create_api(settings, Store(settings.store_db)), port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
