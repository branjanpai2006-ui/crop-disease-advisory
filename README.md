# Arabian Jasmine Leaf Condition Screening and Agricultural Advisory

A Flask prototype for screening Arabian Jasmine (*Jasminum sambac*) leaves. It provides an eight-class condition match, Kannada/English results and guided chat, conservative next steps, confidence display, and local detection history.

## Clone the repository

Keras model files are stored with Git LFS. Install Git LFS before cloning, then run `git lfs install`. If you already cloned the repository without the source model, run `git lfs pull`.

## Prepare the Arabian Jasmine model

The app's Jasmine model is trained from the [Arabian Jasmine Leaf Condition Dataset (AJLCD-2025)](https://data.mendeley.com/datasets/nwdzwk89zs/1), which contains 6,315 images in eight classes. The dataset download is about 2.14 GiB and requires an internet connection.

1. Install Python 3.10 or 3.11 and create an environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Ensure `models/plant_disease_recog_model_pwp.keras` is present; Git LFS downloads it when cloning with Git LFS installed. This is the EfficientNetB4 transfer-learning source model.
4. Run `python train_arabian_jasmine.py`. The script downloads the dataset into the ignored `data/arabian_jasmine/` directory, fine-tunes an eight-class model, and saves `models/arabian_jasmine_model.keras`.
5. To only download the images, run `python train_arabian_jasmine.py --download-only`. Rerunning training reuses complete downloads.

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0). Cite: Rokonozzaman Ayon et al., *Arabian Jasmine Leaf Condition Dataset (AJLCD-2025)*, Mendeley Data, DOI: [10.17632/nwdzwk89zs.1](https://doi.org/10.17632/nwdzwk89zs.1). The source dataset names one class `Cholorosis`; the training script maps that spelling to `Chlorosis`.

## Train the leaf gate

The app uses a separate two-class EfficientNet gate before running the Jasmine classifier. The labelled gate dataset is not included; provide representative images in this layout:

```text
data/leaf_gate/
  leaf/
  not_leaf/
```

Put clear leaf photos in `leaf/` and varied non-leaf photos in `not_leaf/` (for example flowers, fruit, soil, people, objects, and screenshots). Keep separate field photos out of training and validation for a final check. The model learns these labels, so use correctly labelled, representative images from the environments where the app will be used.

With the source model present, train the gate:

```text
python train_leaf_detector.py
```

The script saves `models/leaf_detector.keras`. It reserves a validation split, saves the best validation checkpoint, and optionally fine-tunes the last EfficientNetB4 layers. The app accepts an image only when the gate predicts `leaf` with a score of at least `LEAF_GATE_THRESHOLD` (currently 0.80). This softmax score is not calibrated confidence, so the cutoff is only a conservative screen and cannot guarantee rejection of every non-leaf image. Include varied mobile-camera non-leaf photos in `not_leaf/`, and reserve separate mobile photos of both classes for validation before deployment.

At runtime, the free-tier configuration runs one prediction at a time and loads the leaf gate and Jasmine classifier sequentially, releasing each model after inference to reduce peak memory. This can make uploads slower. If Render still reports out-of-memory restarts, deploy smaller models or upgrade the service's memory.

## Run locally

After training both models, ensure `models/arabian_jasmine_model.keras` and `models/leaf_detector.keras` are present, run `python app.py`, and open `http://127.0.0.1:5000`. Set `ARABIAN_JASMINE_MODEL_PATH` or `LEAF_DETECTOR_MODEL_PATH` if either model is stored elsewhere. Uploads are rejected if the leaf gate is missing or fails; the app does not fall back to the 39-class model.

TensorFlow may require a compatible platform build.

## Install on a phone

The app is installable as a PWA on iPhone and Android when served from an HTTPS URL. `http://127.0.0.1:5000` is only reachable on the computer running Flask and cannot be used from a phone.

- iPhone: open the HTTPS URL in Safari, tap Share, then Add to Home Screen.
- Android: open the HTTPS URL in Chrome, tap the menu, then Install app or Add to Home screen.

The app must be deployed to an HTTPS host before these installation steps will work. Set a strong `SECRET_KEY` for any public deployment.

## Deploy a mobile-ready web app

The repository includes a Render Blueprint and Dockerfile for a stable HTTPS URL:

1. Train the leaf gate and push this repository, including `models/leaf_detector.keras` and the Jasmine model files, to GitHub using Git LFS.
2. In Render, choose **New > Blueprint**, connect the repository, and deploy the `render.yaml` configuration.
3. Wait for the service to finish its first build, then open its `onrender.com` URL on your phone.
4. Install it from the browser: in Safari tap **Share > Add to Home Screen**; in Chrome tap **Install app** or **Add to Home screen**.

The free Render plan is suitable for a demo, not guaranteed always-on service: it sleeps after 15 minutes without traffic, the first visit after sleep can take about a minute, and local history is lost when the service restarts. For an always-on app and durable history, use a paid instance and persistent database/storage. The free instance has limited memory, so verify model loading after deployment.

## Model and data notes

- Architecture: EfficientNetB4 feature extractor with an eight-class output head trained on AJLCD-2025.
- Before the Jasmine classifier runs, a separately trained two-class gate accepts only images predicted as `leaf` (class index 0) with a score of at least 0.80. It screens for leaf presence, not Arabian Jasmine species; the score is uncalibrated, and the gate can still accept unfamiliar non-leaf images or reject real leaves. Validate it on separate field and mobile-camera photos.
- Classes: Anthracnose, Chlorosis, Dried Leaf, Healthy, Initial Stage, Leaf Blight, Leaf Spot, and Pest Damage. “Initial Stage” is the dataset's broad label, not a diagnosis of a specific disease.
- Input: Both models receive RGB images resized to 160×160 with pixel values in the 0–255 range.
- The dataset was collected in Bangladesh and contains processed leaf images with white backgrounds; use a clear leaf photo against a plain light background for a closer match. Accuracy on these images does not guarantee performance on other cultivars, locations, cameras, or field conditions; confirm results with a local horticulture expert.
- Images are processed in memory and not saved. SQLite stores the original filename, predicted class, confidence, and timestamp in `history.sqlite3`.
- The result screen has an English/Kannada switch that preserves the latest prediction. The farmer help chat is a small rule-guided Q&A flow, not a generative AI service.
- Marketplace links are generic Arabian Jasmine condition searches (Amazon India, Flipkart, AgriBegri), not endorsements or treatment recommendations. Check the current product label and consult a local horticulture expert before use. Do not infer pesticide dose from the model.

## Advisory and safety

Advice is informational and conservative. This prototype does not prescribe chemical products or doses. Confirm symptoms with a local agricultural extension officer before treatment, especially for rapidly spreading or regulated diseases. The confidence score is a model score, not calibrated diagnostic certainty.

For a shared or public deployment, configure a strong `SECRET_KEY`, enable HTTPS, review privacy and retention needs, and add authentication and rate limiting. This local student prototype binds to Flask's development server.
