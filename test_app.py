import io
import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import app as app_module


class FixedModel:
    def __init__(self, class_index: int, class_count: int, confidence: float = 1.0) -> None:
        self.class_index = class_index
        self.class_count = class_count
        self.confidence = confidence
        self.calls = 0

    def predict_on_batch(self, batch: np.ndarray) -> np.ndarray:
        self.calls += 1
        scores = np.full(
            (len(batch), self.class_count),
            (1 - self.confidence) / (self.class_count - 1),
            dtype=np.float32,
        )
        scores[:, self.class_index] = self.confidence
        return scores


class PredictRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_testing = app_module.app.config["TESTING"]
        self.db = sqlite3.connect(":memory:")
        self.connect_patcher = patch.object(app_module.sqlite3, "connect", return_value=self.db)
        self.connect_patcher.start()
        app_module.init_db()
        app_module.app.config["TESTING"] = True
        self.client = app_module.app.test_client()

    def tearDown(self) -> None:
        self.connect_patcher.stop()
        self.db.close()
        app_module.app.config["TESTING"] = self.original_testing

    @staticmethod
    def image_upload() -> tuple[io.BytesIO, str]:
        image = Image.new("RGB", (32, 32), color="green")
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        stream.seek(0)
        return stream, "test.png"

    def test_home_page_does_not_load_models(self) -> None:
        with patch.object(app_module, "get_leaf_detector") as detector, patch.object(
            app_module, "get_model"
        ) as jasmine:
            response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        detector.assert_not_called()
        jasmine.assert_not_called()

    def test_not_leaf_prediction_is_rejected_before_jasmine_model(self) -> None:
        detector = FixedModel(1, app_module.LEAF_GATE_CLASS_COUNT)
        jasmine = FixedModel(3, len(app_module.CLASSES))

        with patch.object(app_module, "get_leaf_detector", return_value=detector), patch.object(
            app_module, "get_model", return_value=jasmine
        ):
            response = self.client.post(
                "/predict",
                data={"leaf_image": self.image_upload(), "lang": "en"},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(detector.calls, 1)
        self.assertEqual(jasmine.calls, 0)
        with self.client.session_transaction() as browser_session:
            self.assertIn("could not confirm a clear leaf", browser_session["_flashes"][0][1])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM detections").fetchone()[0], 0)

    def test_missing_leaf_gate_fails_closed(self) -> None:
        jasmine = FixedModel(3, len(app_module.CLASSES))

        with patch.object(
            app_module,
            "get_leaf_detector",
            side_effect=FileNotFoundError("train the leaf gate first"),
        ), patch.object(app_module, "get_model", return_value=jasmine):
            response = self.client.post(
                "/predict",
                data={"leaf_image": self.image_upload(), "lang": "en"},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(jasmine.calls, 0)
        with self.client.session_transaction() as browser_session:
            self.assertIn("not trained yet", browser_session["_flashes"][0][1])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM detections").fetchone()[0], 0)

    def test_low_confidence_leaf_gate_is_rejected(self) -> None:
        detector = FixedModel(0, app_module.LEAF_GATE_CLASS_COUNT, confidence=0.79)
        jasmine = FixedModel(3, len(app_module.CLASSES))

        with patch.object(app_module, "get_leaf_detector", return_value=detector), patch.object(
            app_module, "get_model", return_value=jasmine
        ):
            response = self.client.post(
                "/predict",
                data={"leaf_image": self.image_upload(), "lang": "en"},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(jasmine.calls, 0)
        with self.client.session_transaction() as browser_session:
            self.assertIn("could not confirm a clear leaf", browser_session["_flashes"][0][1])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM detections").fetchone()[0], 0)

    def test_leaf_prediction_runs_jasmine_model(self) -> None:
        detector = FixedModel(
            0, app_module.LEAF_GATE_CLASS_COUNT, confidence=app_module.LEAF_GATE_THRESHOLD
        )
        jasmine = FixedModel(3, len(app_module.CLASSES))
        model_events: list[str] = []

        def get_jasmine():
            model_events.append("jasmine_loaded")
            return jasmine

        with patch.object(app_module, "get_leaf_detector", return_value=detector), patch.object(
            app_module, "_release_leaf_detector", side_effect=lambda: model_events.append("leaf_released")
        ), patch.object(
            app_module, "get_model", side_effect=get_jasmine
        ), patch.object(
            app_module, "_release_model", side_effect=lambda: model_events.append("jasmine_released")
        ):
            response = self.client.post(
                "/predict",
                data={"leaf_image": self.image_upload(), "lang": "en"},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(detector.calls, 1)
        self.assertEqual(jasmine.calls, 1)
        self.assertEqual(
            model_events,
            ["leaf_released", "jasmine_loaded", "jasmine_released"],
        )
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM detections").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
