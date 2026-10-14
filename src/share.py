"""Expose the local Streamlit server via ngrok."""

import asyncio
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("share")

try:
    import ngrok
except ImportError:
    logger.error("'ngrok' package not found. Please run: uv add ngrok")
    sys.exit(1)


async def main() -> None:
    """Start ngrok tunnel to the Streamlit port."""
    token = os.environ.get("NGROK_AUTHTOKEN")
    if not token:
        logger.error("NGROK_AUTHTOKEN not found in environment.")
        logger.error(
            "  1. Get your token at https://dashboard.ngrok.com/get-started/your-authtoken"
        )
        logger.error("  2. Add it to your .env file: NGROK_AUTHTOKEN=<your-token>")
        sys.exit(1)

    if not os.environ.get("AUTH_PASSWORD"):
        logger.error("AUTH_PASSWORD not set: refusing to expose the app publicly without it.")
        logger.error("  Add it to your .env file: AUTH_PASSWORD=<password>")
        sys.exit(1)

    target = os.environ.get("SHARE_TARGET", "8501")

    try:
        # Stub types forward() as sync; inside a running event loop it returns an awaitable
        listener = await ngrok.forward(target, authtoken=token)  # type: ignore[misc]

        logger.info(f"Public URL: {listener.url()}")
        logger.info(f"  Forwarding to: localhost:{target}")
        logger.info("  Press Ctrl+C to stop.")

        await asyncio.Event().wait()
    except Exception as e:
        logger.error(f"Failed to start ngrok: {e}")
        sys.exit(1)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
