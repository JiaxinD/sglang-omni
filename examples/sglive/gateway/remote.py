"""The screen of the connected client, which reads and operates it for the gateway. Behind --client-screen."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Awaitable, Callable

ACTIONS = {"type_text": "type", "press_key": "key"}
MAX_APP_CHARACTERS = 100


class ClientScreen:
    """Stands in for the page of a browser. Each call to the client has an id, and the client answers it once."""

    url = "desktop://client"

    def __init__(self, send: Callable[[dict], Awaitable[None]]) -> None:
        self.send = send
        # Whether the client said that it answers calls.
        self.ready = False
        # The app where the user began to speak.
        self.app = ""
        self.call_ids = itertools.count(1)
        self.waiting: dict[str, asyncio.Future[dict]] = {}

    async def title(self) -> str:
        return self.app or "unknown"

    async def act(self, action: dict) -> dict:
        """Has no timeout: the client may ask the user first."""
        name = ACTIONS.get(action["action"], action["action"])
        return await self.call("act", {**action, "action": name})

    async def call(self, name: str, arguments: dict) -> dict:
        call_id = f"call-{next(self.call_ids)}"
        result = self.waiting[call_id] = asyncio.get_running_loop().create_future()
        try:
            await self.send(
                {
                    "type": "call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                }
            )
            return await result
        finally:
            del self.waiting[call_id]

    def answer(self, call_id: object, output: object) -> None:
        """Ignores a result that nothing waits for: a stop leaves its call at once, and the client still answers."""
        result = self.waiting.get(call_id) if isinstance(call_id, str) else None
        if result is not None and not result.done():
            result.set_result(output if isinstance(output, dict) else {})
