from dev.mock_model import choose_reply


def test_probe_ok():
  reply = choose_reply({
      "messages": [{"role": "user", "content": "Reply with the word OK."}],
  })
  assert reply["content"] == "OK"


def test_smoke_writes_hello():
  reply = choose_reply({
      "messages": [
          {"role": "system", "content": "You are an expert engineer"},
          {"role": "user", "content": "Create a file named `hello.txt` ... HELLO"},
      ],
      "tools": [{"type": "function", "function": {"name": "write_file"}}],
  })
  assert reply["tool_calls"][0]["function"]["name"] == "write_file"
