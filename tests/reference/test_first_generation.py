import unittest

from zero2vllm.reference.first_generation import encode, read_response, run_lab
from zero2vllm.serving.protocol import encode_event


def event(name, n, **kwargs):
    return encode_event({"event": name, "data": dict(request_id="a", seq=n, **kwargs)})


class FirstGenerationTests(unittest.TestCase):
    def test_template(self):
        self.assertEqual(encode("春夏"), [0, 1, 3, 4, 2])
        self.assertEqual(encode("春夏", False), [3, 4])

    def test_token_steps(self):
        row = run_lab()
        self.assertEqual(row["output"], [13, 5, 13, 13])
        self.assertEqual(row["decoded"], "雨秋雨雨")
        self.assertEqual([s["position"] for s in row["steps"]], [4, 5, 6, 7])
        self.assertEqual(run_lab(chat=False)["output"], [13] * 4)

    def test_bad_requests(self):
        for text in ("", "春"*17, "始", "a"):
            with self.assertRaises(ValueError):
                encode(text)
        with self.assertRaises(ValueError):
            run_lab(limit=0)

    def test_receipt(self):
        stream = (event("accepted", 0) + event("token", 1, token_id=13, index=0)
                  + event("done", 2, output_tokens=1))
        self.assertEqual(read_response(stream)["output"], [13])
        self.assertNotIn("request_id", read_response(stream)["events"][0])

    def test_break_and_reorder(self):
        for suffix in (b"", event("done", 2, output_tokens=0),
                       event("error", 1, output_tokens=0), b"data: "):
            with self.assertRaises(ValueError):
                read_response(event("accepted", 0) + suffix)
