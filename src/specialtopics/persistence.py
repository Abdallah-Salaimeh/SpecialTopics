import asyncio
import json

from . import storage


class RankingPersistenceMiddleware:
    """Save successful /rank responses before returning them to the caller."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        is_rank_request = (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and scope.get("path") == "/rank"
        )

        if not is_rank_request:
            await self.app(scope, receive, send)
            return

        request_chunks = []

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            if message["type"] != "http.request":
                continue

            request_chunks.append(message.get("body", b""))

            if not message.get("more_body", False):
                break

        request_body = b"".join(request_chunks)
        request_body_sent = False
        response_messages = []

        async def replay_receive():
            nonlocal request_body_sent

            if not request_body_sent:
                request_body_sent = True
                return {
                    "type": "http.request",
                    "body": request_body,
                    "more_body": False,
                }

            return {"type": "http.disconnect"}

        async def capture_send(message):
            response_messages.append(message)

        await self.app(scope, replay_receive, capture_send)

        status_code = next(
            (
                message["status"]
                for message in response_messages
                if message["type"] == "http.response.start"
            ),
            500,
        )

        response_body = b"".join(
            message.get("body", b"")
            for message in response_messages
            if message["type"] == "http.response.body"
        )

        if status_code == 200:
            payload = json.loads(response_body)
            await asyncio.to_thread(
                storage.save_ranked_cves,
                payload,
            )

        for message in response_messages:
            await send(message)