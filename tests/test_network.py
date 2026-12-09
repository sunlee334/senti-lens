import unittest

import torch

from senti_lens.data import LABELS, Evaluation, Span
from senti_lens.model import Network


class NetworkTests(unittest.TestCase):
    def setUp(self):
        # Restore global settings so these tests can share a process with callers.
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.manual_seed(812)
        torch.set_num_threads(1)
        self.net = Network(16, 16)
        self.query = torch.tensor([2, 1, 3, 4])
        self.answer = torch.tensor([5, 6, 7, 8, 9])
        self.empty = torch.empty(0, dtype=torch.long)

    def test_learning_full_links_and_empty_answer_labels(self):
        # One shared judgment applies to two different targets with opposite
        # polarities. A different answer has an unidentified target.
        evidence = Span("answer", 0, 4)
        shared = (
            Evaluation(Span("query", 0, 1), None, evidence, "positive"),
            Evaluation(Span("query", 2, 3), None, evidence, "negative"),
        )
        unknown = (Evaluation(None, None, Span("answer", 1, 2), "neutral"),)
        fact = torch.tensor([9, 10])
        other_answer = torch.tensor([11, 12])
        examples = [
            (self.query, self.answer, 1, shared),
            (self.query, fact, None, ()),
            (self.query, other_answer, None, unknown),
            (self.query, self.empty, 1, None),
        ]

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.008)
        for _ in range(75):
            for example in examples:
                optimizer.zero_grad()
                self.net.loss(*example).backward()
                optimizer.step()
            query_label, records = self.net.predict(self.query, self.answer)
            if (tuple(records) == shared and not self.net.predict(self.query, fact)[1]
                    and tuple(self.net.predict(self.query, other_answer)[1]) == unknown):
                break
        self.assertEqual(tuple(records), shared)
        self.assertEqual(self.net.predict(self.query, fact)[1], [])
        self.assertEqual(tuple(self.net.predict(self.query, other_answer)[1]), unknown)
        self.assertEqual(self.net.predict(self.query, self.empty), (query_label, []))

    def test_loss_masks_unsupervised_heads(self):
        self.net.loss(self.query, self.answer, 2, None).backward()
        self.assertIsNotNone(self.net.query_head.weight.grad)
        self.assertIsNone(self.net.relations[0].weight.grad)
        self.assertIsNone(self.net.start.weight.grad)
        self.net.zero_grad(set_to_none=True)

        self.net.loss(self.query, self.answer, None, ()).backward()
        self.assertIsNone(self.net.query_head.weight.grad)
        self.assertGreater(self.net.relations[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.net.start.weight.grad.abs().sum().item(), 0)

    def test_forced_evidence_and_links_are_preserved(self):
        e1, e2 = Span("answer", 0, 2), Span("answer", 3, 5)
        links = ((None, None, e2), (Span("query", 0, 1), None, e1))
        with torch.no_grad():
            self.net.relations[-1].weight[0].zero_()
            self.net.relations[-1].bias[0] = -100.
        _, rows = self.net.predict(self.query, self.answer)
        self.assertEqual(rows, [])
        _, rows = self.net.predict(self.query, self.answer, gold_evidence=(e2, e1, e2))
        self.assertEqual(rows, [])
        _, rows = self.net.predict(self.query, self.answer, gold_evidence_forced=(e2, e1, e2))
        self.assertEqual([row.evidence for row in rows], [e1, e2])
        _, rows = self.net.predict(self.query, self.answer, gold_links=links)
        self.assertEqual({(r.target, r.aspect, r.evidence) for r in rows}, set(links))
        self.assertTrue(all(r.sentiment in LABELS for r in rows))

    def test_same_evidence_as_inference_preserves_every_thresholded_link(self):
        with torch.no_grad():
            self.net.width_bias.weight[:, 2].fill_(100.)
            self.net.relations[-1].weight[0].zero_()
        role = self.net.proposal_spans(self.query, self.answer)["evidence"]
        self.assertEqual(len(role.top_k), 12)
        self.assertEqual(role.accepted, role.top_k)
        for bias in (-100., 100.):
            with torch.no_grad():
                self.net.relations[-1].bias[0] = bias
            normal = self.net.predict(self.query, self.answer)
            diagnostic = self.net.predict(self.query, self.answer, gold_evidence=role.accepted)
            self.assertEqual(normal, diagnostic)
            self.assertEqual(bool(normal[1]), bias > 0)
        with torch.no_grad():
            self.net.width_bias.weight[:, 2].fill_(-100.)
        role = self.net.proposal_spans(self.query, self.answer)["evidence"]
        self.assertEqual(len(role.top_k), 12)
        self.assertEqual(role.accepted, ())

    def test_every_span_stays_inside_its_source_and_has_text(self):
        query = torch.tensor([1, 2, 1])
        answer = torch.tensor([1, 3])
        features = self.net._features(self.net._encode(query), self.net._encode(answer))
        all_scores = self.net._span_scores(features, query, answer)
        ids = [*query.tolist(), *answer.tolist()]
        for role, scores in enumerate(all_scores):
            for start in range(len(ids)):
                for last in range(len(ids)):
                    within_source = (start < len(query)) == (last < len(query))
                    contains_text = any(token != 1 for token in ids[start:last + 1])
                    evidence_in_answer = role != 2 or start >= len(query)
                    self.assertEqual(
                        bool(scores[start, last].isfinite()),
                        within_source and contains_text and evidence_in_answer,
                    )
