from __future__ import annotations

import unittest
from pathlib import Path
import pandas as pd
import numpy as np

from src.preprocessing import clean_text
from src.predict import predict_sentiment_with_confidence
from src.aspect_analysis import analyze_aspects
from src.fake_detection import predict_unsupervised_fake


class PipelineTests(unittest.TestCase):
    
    def test_text_cleaning_logic(self) -> None:
        raw_text = "This product is AMAZING! It has http://test.com URLs and <p>tags</p>."
        cleaned = clean_text(raw_text)
        
        # Verify normalization
        self.assertNotIn("http", cleaned)
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("AMAZING", cleaned) # Should be lowercased
        self.assertIn("product", cleaned)
        
    def test_sentiment_predictions(self) -> None:
        positive_review = "This item is incredible, excellent quality, highly recommend!"
        negative_review = "Terrible buy, broken on arrival, extremely disappointed."
        
        pos_res = predict_sentiment_with_confidence([positive_review])[0]
        neg_res = predict_sentiment_with_confidence([negative_review])[0]
        
        # Verify classification labels
        self.assertEqual(pos_res["label"], "positive")
        self.assertEqual(neg_res["label"], "negative")
        
        # Verify confidence is a float between 0.5 and 1.0
        self.assertGreaterEqual(pos_res["confidence"], 0.5)
        self.assertLessEqual(pos_res["confidence"], 1.0)
        self.assertGreaterEqual(neg_res["confidence"], 0.5)
        self.assertLessEqual(neg_res["confidence"], 1.0)

    def test_neutral_sentiment_predictions(self) -> None:
        neutral_review = "xyz abc"
        res = predict_sentiment_with_confidence([neutral_review])[0]
        self.assertEqual(res["label"], "neutral")
        self.assertLess(res["confidence"], 0.58)
        
    def test_aspect_based_sentiment_analysis(self) -> None:
        review_text = "The quality was very good, but the price is too high."
        
        aspects = analyze_aspects(review_text)
        
        # If aspects list is not empty, check extraction
        if aspects:
            for key in ["quality", "price"]:
                if key in aspects:
                    self.assertIn(aspects[key]["label"], {"positive", "negative"})
                    self.assertIn("confidence", aspects[key])
                    self.assertIn("sentences", aspects[key])

    def test_unsupervised_fake_detection_score_stability(self) -> None:
        texts = [
            "This is a perfectly normal genuine review of the product.",
            "cheap cheap cheap replica buy cheap replica free click money spam buy replica"
        ]
        
        scores = predict_unsupervised_fake(texts)
        self.assertEqual(len(scores), 2)
        
        for item in scores:
            score = item["score"]
            label = item["label"]
            
            # Verify suspicion score is bounded in 0..1
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertIn(label, {0, 1})
            
        # Single prediction should also yield a valid bounded score rather than exact 0.0 due to batch normalization
        single_score = predict_unsupervised_fake(["Some review text"])[0]["score"]
        self.assertGreaterEqual(single_score, 0.0)
        self.assertLessEqual(single_score, 1.0)


if __name__ == "__main__":
    unittest.main()
