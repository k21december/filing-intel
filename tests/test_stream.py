import gzip
from datetime import datetime, timezone

import pytest

from stream import consumer, producer

EV = {"accession": "0001628280-26-078963", "cik": "2110117", "company": "ITG",
      "form": "8-K/A", "filing_index_url": "x", "feed_updated_ts": "2026-12-14T22:30:30Z"}
ACC_TS = datetime(2026, 12, 14, 22, 30, 12, tzinfo=timezone.utc)


class FakeS3:
    def __init__(self):
        self.puts = []

    def put_object(self, **kw):
        self.puts.append(kw)


def test_process_puts_gzip_text_with_metadata():
    s3 = FakeS3()
    key, _, acc_epoch = consumer.process(EV, s3, fetch=lambda e: ("Item 2.02 results", ACC_TS))
    assert key == "raw/8-K_A/2026/12/14/0001628280-26-078963.txt.gz"
    assert acc_epoch == ACC_TS.timestamp()
    put = s3.puts[0]
    assert put["Bucket"] == "filing-intel-38d1bbd7" and put["Key"] == key
    assert gzip.decompress(put["Body"]).decode() == "Item 2.02 results"
    assert put["Metadata"]["accepted_ts"] == "2026-12-14T22:30:12Z"


def test_process_rejects_other_forms_and_empty_text():
    s3 = FakeS3()
    with pytest.raises(ValueError):
        consumer.process({**EV, "form": "4/A"}, s3, fetch=lambda e: ("x", ACC_TS))
    with pytest.raises(ValueError):
        consumer.process(EV, s3, fetch=lambda e: ("  ", ACC_TS))
    assert s3.puts == []


def test_seen_lru_bounded_and_persistent(tmp_path):
    p = tmp_path / "seen.json"
    s = producer.SeenLRU(p, maxlen=3)
    for a in "abcd":
        s.add(a)
    s.save()
    s2 = producer.SeenLRU(p, maxlen=3)
    assert "a" not in s2 and all(x in s2 for x in "bcd")


class FakeMsg:
    def __init__(self, k):
        self.k = k

    def key(self):
        return self.k.encode()


class FakeProducer:
    def __init__(self, fail=()):
        self.sent, self.fail, self.cbs = [], set(fail), []

    def produce(self, topic, key, value, on_delivery):
        self.sent.append(key)
        self.cbs.append((on_delivery, key))

    def flush(self, timeout):
        for cb, key in self.cbs:
            cb("boom" if key in self.fail else None, FakeMsg(key))
        self.cbs = []


def test_publish_dedupes_and_only_marks_acked(tmp_path):
    seen = producer.SeenLRU(tmp_path / "s.json")
    evs = [{**EV, "accession": a} for a in ("a1", "a2")]
    p = FakeProducer(fail={"a2"})
    assert producer.publish_new(p, evs, seen) == 1
    assert "a1" in seen and "a2" not in seen  # failed delivery retried next poll
    p2 = FakeProducer()
    assert producer.publish_new(p2, evs, seen) == 1 and p2.sent == ["a2"]
