from unittest.mock import AsyncMock
import json
import pytest
from app.services.memory import RedisChatMemory

class FakePipeline:
    def __init__(self, redis):
        self.redis = redis
        self.commands = []
    def rpush(self, key, value):
        self.commands.append(("rpush", key, value)); return self
    def ltrim(self, key, start, end):
        self.commands.append(("ltrim", key, start, end)); return self
    def expire(self, key, ttl):
        self.commands.append(("expire", key, ttl)); return self
    async def execute(self):
        for command in self.commands:
            if command[0] == "rpush":
                self.redis.data.setdefault(command[1], []).append(command[2])
            elif command[0] == "ltrim":
                _, key, start, end = command
                items = self.redis.data.get(key, [])
                self.redis.data[key] = items[start:] if end == -1 else items[start:end + 1]
        return []

class FakeRedis:
    def __init__(self):
        self.data = {}
        self.pipeline_obj = None
    def pipeline(self, transaction=True):
        self.pipeline_obj = FakePipeline(self); return self.pipeline_obj
    async def lrange(self, key, start, end):
        return self.data.get(key, [])[start:] if end == -1 else self.data.get(key, [])[start:end+1]
    async def delete(self, key):
        self.data.pop(key, None)
    async def aclose(self):
        pass

@pytest.mark.asyncio
async def test_save_and_get_history():
    redis = FakeRedis()
    memory = RedisChatMemory(redis_client=redis)
    await memory.save_message("s1", "user", "Hi")
    history = await memory.get_history("s1")
    assert history == [{"role": "user", "content": "Hi"}]

@pytest.mark.asyncio
async def test_save_exchange():
    redis = FakeRedis()
    memory = RedisChatMemory(redis_client=redis)
    await memory.save_exchange("s1", "Hi", "Hello")
    assert await memory.get_history("s1") == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]

@pytest.mark.asyncio
async def test_save_message_rejects_invalid_role():
    memory = RedisChatMemory(redis_client=FakeRedis())
    with pytest.raises(ValueError, match="Invalid message role"):
        await memory.save_message("s1", "system", "bad")

@pytest.mark.asyncio
async def test_clear_history():
    redis = FakeRedis()
    memory = RedisChatMemory(redis_client=redis)
    await memory.save_message("s1", "user", "Hi")
    await memory.clear_history("s1")
    assert await memory.get_history("s1") == []

@pytest.mark.asyncio
async def test_session_keys_are_separated():
    redis = FakeRedis()
    memory = RedisChatMemory(redis_client=redis)
    await memory.save_message("one", "user", "A")
    await memory.save_message("two", "user", "B")
    assert (await memory.get_history("one"))[0]["content"] == "A"
    assert (await memory.get_history("two"))[0]["content"] == "B"

@pytest.mark.asyncio
async def test_close_closes_redis():
    redis = FakeRedis()
    redis.aclose = AsyncMock()
    memory = RedisChatMemory(redis_client=redis)
    await memory.close()
    redis.aclose.assert_awaited_once()
