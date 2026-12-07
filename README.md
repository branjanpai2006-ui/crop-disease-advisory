# AI-Based Crop Disease Detection and Intelligent Agricultural Advisory Framework Using Deep Learning

A Flask prototype based on the supplied synopsis, training notebook, and 39-class Keras model. It provides image screening, a switchable Kannada/English results and guided chat, disease-specific next steps, marketplace search links, confidence display, and local detection history.

## Clone the repository

The Keras model is stored with Git LFS. Install Git LFS before cloning, then run `git lfs install`. If you already cloned the repository without the model, run `git lfs pull`.

## Run locally

1. Install Python 3.10 or 3.11 and create an environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Ensure `models/plant_disease_recog_model_pwp.keras` is present; Git LFS downloads it when cloning with Git LFS installed.
4. Run `python app.py`, then open `http://127.0.0.1:5000`.

TensorFlow may require a compatible platform build. Set `PLANT_MODEL_PATH` if the model is stored elsewhere.

## Install on a phone

The app is installable as a PWA on iPhone and Android when served from an HTTPS URL. `http://127.0.0.1:5000` is only reachable on the computer running Flask and cannot be used from a phone.

- iPhone: open the HTTPS URL in Safari, tap Share, then Add to Home Screen.
- Android: open the HTTPS URL in Chrome, tap the menu, then Install app or Add to Home screen.

The app must be deployed to an HTTPS host before these installation steps will work. Set a strong `SECRET_KEY` for any public deployment.

## Model and data notes

- Architecture: EfficientNetB4 feature extractor with a 39-class output head.
- Input: RGB image resized to 160×160. This app supplies RGB pixel values in the 0–255 range, matching the notebook pipeline where EfficientNet preprocessing is embedded in the saved model.
- The training notebook reports 96.45% test accuracy on its held-out split. This is the notebook's result, not an independent validation or a guarantee for field images.
- Class order is copied from the notebook's `image_dataset_from_directory` output. Keep it aligned if replacing the model.
- Images are processed in memory and not saved. SQLite stores the original filename, predicted class, confidence, and timestamp in `history.sqlite3`.
- The result screen has an English/Kannada switch that preserves the latest prediction. The farmer help chat is a small rule-guided Q&A flow, not a generative AI service.
- Marketplace links are crop/disease search results (Amazon India, Flipkart, AgriBegri), not endorsements or verified prescriptions for a specific item. Always check the current product label for crop and disease coverage and consult the local agriculture officer. Do not infer pesticide dose from the model.

## Advisory and safety

Advice is informational and conservative. This prototype does not prescribe chemical products or doses. Confirm symptoms with a local agricultural extension officer before treatment, especially for rapidly spreading or regulated diseases. The confidence score is a model score, not calibrated diagnostic certainty.

For a shared or public deployment, configure a strong `SECRET_KEY`, enable HTTPS, review privacy and retention needs, and add authentication and rate limiting. This local student prototype binds to Flask's development server.
