import os
import tempfile
import time
import pytest
from utils import *

server = ServerPreset.tinyllama2()

class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0
    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content
    def wait_for_tag(self, tag, timeout=10):
        deadline = time.time() + timeout
        content = ""
        while True:
            content += self.drain()
            if tag in content:
                return content
            if time.time() >= deadline:
                raise AssertionError(f"timed out waiting for {tag!r} in {self.path}")
            time.sleep(0.01)

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_predict = 4
    server.temperature = 0.0
    server.server_slots = True
    server.cache_ram = 100
    server.kv_unified = True
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    yield
    os.environ.pop("LLAMA_SERVER_LAZY_IDLE_SLOTS", None)
    os.environ.pop("LLAMA_SERVER_CACHE_KEEP", None)


LONG_PROMPT = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
    "He met many creatures along the way including dragons and fairies "
    "and wizards who helped him on his noble quest to save the kingdom."
)

# the tiny test model has a 512-token unified cache for both slots, so these two prompts
# together do not fit: the second one has to make room in the KV cache
PROMPT_A = LONG_PROMPT * 2
PROMPT_B = "Meanwhile, " + LONG_PROMPT * 2


# by default an idle slot keeps its KV; the KV-full path saves it to cache-ram before clearing it
def test_idle_slots_stay_resident():
    global server
    server.start()
    log = LogReader(server.log_path)

    # verify feature is enabled
    log.wait_for_tag("__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__")

    res = server.make_request("POST", "/completion", data={
        "prompt": PROMPT_A,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    original_prompt_n = res.body["timings"]["prompt_n"]

    # the idle slot is not saved and cleared when another task starts
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log.drain()

    # overflow the unified KV cache: the idle slot is saved to cache-ram and only then cleared
    res = server.make_request("POST", "/completion", data={
        "prompt": PROMPT_B,
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "making room in the KV cache: saving and clearing idle slot" in log.drain()

    # the cleared conversation comes back from cache-ram instead of being recomputed
    res = server.make_request("POST", "/completion", data={
        "prompt": PROMPT_A,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > 0
    assert res.body["timings"]["prompt_n"] < original_prompt_n
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log.drain()


# LLAMA_SERVER_LAZY_IDLE_SLOTS=0: the eager behaviour (save and clear every idle slot on a new task)
def test_idle_slots_eager_kill_switch():
    global server
    os.environ["LLAMA_SERVER_LAZY_IDLE_SLOTS"] = "0"
    server.start()
    log = LogReader(server.log_path)

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    original_prompt_n = res.body["timings"]["prompt_n"]

    # slot 0 is the only slot with KV — should NOT be cleared
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) == 0

    # launching slot 1 saves and clears idle slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    log.wait_for_tag("__TEST_TAG_CACHE_IDLE_SLOT__")
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) == 0
    assert res.body[1].get("n_prompt_tokens", 0) > 0

    # re-send the same prompt — should restore from cache-ram
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > 0
    assert res.body["timings"]["prompt_n"] < original_prompt_n
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) == 0


@pytest.mark.parametrize("n_slots,n_ctx,cache_ram,n_tokens_a,n_tokens_b", [
    (2, 512, 100, 350, 300),
    (3, 512, 100, 350, 300),
    # Both prompts fit in KV, but their states do not fit together in RAM.
    (2, 2048, 1, 1200, 700),
])
def test_restore_under_cache_pressure(n_slots, n_ctx, cache_ram, n_tokens_a, n_tokens_b):
    global server
    server.n_slots = n_slots
    server.n_ctx = n_ctx
    server.cache_ram = cache_ram
    server.override_kv = f"llama.context_length=int:{n_ctx}"
    server.start()

    res = server.make_request("POST", "/tokenize", data={"content": "Hello world"})
    assert res.status_code == 200
    tokens = res.body["tokens"]
    prompt_a = [tokens[0]] * n_tokens_a
    prompt_b = [tokens[-1]] * n_tokens_b

    for prompt, n_cached in [
        (prompt_a, 0),
        (prompt_a + [tokens[0]] * 10, n_tokens_a),
        (prompt_b, 0),
        (prompt_a + [tokens[0]] * 20, n_tokens_a + 10),
        (prompt_b + [tokens[-1]] * 10, n_tokens_b),
        (prompt_a + [tokens[0]] * 30, n_tokens_a + 20),
    ]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        assert res.body["timings"]["cache_n"] >= n_cached
        assert res.body["timings"]["prompt_n"] <= len(prompt) - n_cached


# two requests on one cached conversation: the second arrives while the slot that restored the entry is still running
@pytest.mark.parametrize("keep", ["1", "0"])
def test_restored_prompt_serves_second_request(keep):
    global server
    os.environ["LLAMA_SERVER_CACHE_KEEP"] = keep
    server.n_ctx = 2048
    server.override_kv = "llama.context_length=int:2048"
    server.start()

    prompt_a = [10 + i % 200 for i in range(400)]
    prompt_b = [300 + i % 200 for i in range(400)]

    # B takes the slot of A, which goes to cache-ram
    for prompt in (prompt_a, prompt_b):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "id_slot": 0, "n_predict": 1})
        assert res.status_code == 200

    # slot 0 restores A and keeps generating
    first = server.make_stream_request("POST", "/completion", data={
        "prompt": prompt_a + [20, 21, 22],
        "id_slot": 0,
        "n_predict": 1000,
        "ignore_eos": True,
        "stream": True,
    })
    next(first)

    res = server.make_request("POST", "/completion", data={"prompt": prompt_a + [30, 31, 32], "id_slot": 1, "n_predict": 1})
    assert res.status_code == 200
    n_cached = res.body["timings"]["cache_n"]

    last = {}
    for last in first:
        pass
    assert last["timings"]["cache_n"] >= len(prompt_a) - 1
    assert last["timings"]["predicted_n"] == 1000

    if keep == "1":
        assert n_cached >= len(prompt_a) - 1
    else:
        assert n_cached == 0


# the same when the cache is full: restoring A saves the slot next to B, which exceeds the limit.  B has to go, not A
def test_restored_prompt_stays_in_full_cache():
    global server
    server.n_ctx = 4096
    server.cache_ram = 1
    server.override_kv = "llama.context_length=int:4096"
    server.start()
    log = LogReader(server.log_path)

    prompt_a = [10 + i % 200 for i in range(700)]
    prompt_b = [300 + i % 200 for i in range(800)]
    prompt_c = [50 + i % 150 for i in range(500)]

    for prompt in (prompt_a, prompt_b, prompt_c):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "id_slot": 0, "n_predict": 1})
        assert res.status_code == 200
    log.drain()

    first = server.make_stream_request("POST", "/completion", data={
        "prompt": prompt_a + [20, 21, 22],
        "id_slot": 0,
        "n_predict": 1000,
        "ignore_eos": True,
        "stream": True,
    })
    next(first)
    assert "cache size limit reached, removing oldest entry" in log.drain()

    res = server.make_request("POST", "/completion", data={"prompt": prompt_a + [30, 31, 32], "id_slot": 1, "n_predict": 1})
    assert res.status_code == 200
    n_cached = res.body["timings"]["cache_n"]

    last = {}
    for last in first:
        pass
    assert last["timings"]["cache_n"] >= len(prompt_a) - 1
    assert last["timings"]["predicted_n"] == 1000
    assert n_cached >= len(prompt_a) - 1


def test_disabled_with_flag():
    global server
    server.no_cache_idle_slots = True
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # Request on different slot — should NOT trigger clearing
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) > 0

    server.stop()
    with open(server.log_path) as f:
        log_text = f.read()
    assert "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__" not in log_text
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log_text
    assert "making room in the KV cache" not in log_text
