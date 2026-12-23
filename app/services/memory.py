import json
from redis.asyncio import Redis
from app.config import settings


class RedisChatMemory:
    def __init__(
        self,
        redis_client: Redis | None = None,
        max_messages: int = 20,
        ttl_seconds: int = 86400,
    ):
        self.redis = redis_client or Redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
        )

        self.max_messages = max_messages
        self.ttl_seconds = ttl_seconds

    def _get_key(self, session_id: str) -> str:
        return f"chat:history:{session_id}"

    async def get_history(
        self,
        session_id: str,
    ) -> list[dict[str, str]]:
        key = self._get_key(session_id)

        messages = await self.redis.lrange(
            key,
            0,
            -1,
        )

        return [
            json.loads(message)
            for message in messages
        ]

    async def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("Invalid message role.")

        key = self._get_key(session_id)

        message = json.dumps(
            {
                "role": role,
                "content": content,
            }
        )

        pipe = self.redis.pipeline(transaction=True)

        pipe.rpush(key, message)

        pipe.ltrim(
            key,
            -self.max_messages,
            -1,
        )

        pipe.expire(
            key,
            self.ttl_seconds,
        )

        await pipe.execute()

    async def save_exchange(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        await self.save_message(
            session_id,
            "user",
            user_message,
        )

        await self.save_message(
            session_id,
            "assistant",
            assistant_message,
        )

    async def clear_history(
        self,
        session_id: str,
    ) -> None:
        await self.redis.delete(
            self._get_key(session_id)
        )

    async def close(self) -> None:
        await self.redis.aclose()
