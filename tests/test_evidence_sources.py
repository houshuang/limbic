import unittest

from limbic.evidence import source_status, unaccounted
from limbic.evidence.__main__ import report
from test_evidence import fixture


def book():
    b = fixture()
    b["sources"].append(dict(id="unread", family="x", work="W", uri="urn:9", edition="e", access="private"))
    return b


class SourceStatus(unittest.TestCase):
    def test_finished_task_does_not_account(self):
        b = book()
        for state in ("done", "Closed", "COMPLETE"):
            b["tasks"] = [dict(id="read-unread", target="unread", state=state)]
            self.assertEqual(source_status(b), {"vol": "cited", "unread": None})
            self.assertEqual(report(b)["unaccounted"], ["unread"])
        b["tasks"][0]["state"] = "review"
        self.assertEqual(source_status(b)["unread"], "queued")

    def test_disposition_record_needs_a_reason(self):
        b = book()
        b["dispositions"] = [dict(id="d1", target="unread", reason=" ", decided_by="ed", decided_on="2026-12-14")]
        self.assertEqual(unaccounted(b), ["unread"])
        b["dispositions"][0]["reason"] = "Same text as vol."
        self.assertEqual(source_status(b)["unread"], "explained")
        self.assertEqual(unaccounted(b), [])

    def test_reported_source_counts_as_cited(self):
        b = book()
        b["claims"][0]["reported_source"] = "unread"
        self.assertEqual(source_status(b)["unread"], "cited")


if __name__ == "__main__":
    unittest.main()
