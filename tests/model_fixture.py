"An OpenAI-compatible test endpoint; not used by the application in normal mode."
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from time import sleep


class ModelFixture(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        demand = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/chat/completions"
        assert demand["model"] == "test-model"
        assert demand["provider"] == {"only": ["test-route"], "order": ["test-route"], "allow_fallbacks": False}
        assert "models" not in demand
        last = demand["messages"][-1]
        original = next(row for row in demand["messages"] if row["role"] == "user")
        repeat = json.loads(original["content"])["question"] == "Проверка повтора геокодирования"
        if last["role"] == "tool" and not repeat:
            result = json.loads(last["content"])
            rows = result.get("result") or []
            names = ", ".join(row["name"] or row["kind"] for row in rows)
            message = {"role": "assistant", "content": f"В снимке: {names}. Меню не проверено."}
            finish = "stop"
        else:
            payload = json.loads(original["content"])
            question, context = payload["question"], payload["context"]
            assert "search_food" in {item["function"]["name"] for item in demand["tools"]}
            if repeat:
                function = {"name": "geocode", "arguments": json.dumps({
                    "street": "Ворошиловский проспект", "housenumber": "99998",
                }, ensure_ascii=False)}
            elif "втор" in question.casefold():
                function = {"name": "place_details", "arguments": json.dumps({"place_id": context["latest_cards"][1]["id"]})}
            else:
                function = {"name": "search_food", "arguments": json.dumps({"query": question}, ensure_ascii=False)}
            sleep(0.35)
            message = {"role": "assistant", "content": None,
                       "tool_calls": [{"id": f"call_test_{len(demand['messages'])}", "type": "function", "function": function}]}
            finish = "tool_calls"
        response = json.dumps({
            "id": "chatcmpl-fixture", "object": "chat.completion", "created": 123,
            "model": "test-model", "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
        }, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 9000), ModelFixture).serve_forever()
