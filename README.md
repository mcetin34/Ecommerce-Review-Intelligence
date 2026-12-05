# E-commerce Review Intelligence | NLP & Machine Learning

An end-to-end natural language processing and machine learning project that analyzes e-commerce electronics reviews, predicts customer star ratings, discovers recurring review topics, and generates feature-level customer sentiment summaries.

## Project objectives

- Predict 1–5 star ratings from review text.
- Explore semantic relationships and recurring themes in customer feedback.
- Compare classification models under class imbalance.
- Demonstrate an e-commerce customer review intelligence workflow using pretrained aspect-based sentiment analysis (ABSA).

## Dataset

The project uses a reproducible random sample of **400,000 reviews** from the Electronics 5-Core research dataset. The primary input is `reviewText` and the prediction target is `overall`.

- Source: [Electronics 5-Core research data (Stanford SNAP)](https://snap.stanford.edu/data/amazon/productGraph/)
- Original file: `reviews_Electronics_5.json.gz`
- Sampling seed: 42
- Training/test split: 320,000 / 80,000 reviews, stratified by rating
- Around 60% of the reviews have five stars.

This is an independent educational project. The full dataset and pretrained model weights are not distributed with this repository. Obtain the data from its source and comply with the applicable dataset terms.

## Methodology

| Stage | Techniques |
|---|---|
| Data preparation | Sampling, date conversion, target distribution |
| Text preprocessing | HTML and punctuation removal, lowercasing, accent removal, tokenization, stopword removal with negation preservation, POS tagging, lemmatization |
| Feature engineering | Bigram/trigram phrase modeling, Bag of Words, TF-IDF, 100-dimensional Word2Vec and mean document embeddings |
| Exploratory NLP | PCA, t-SNE, word similarity, word algebra, named entity recognition, dependency parsing, LDA topic modeling |
| Classification | Random Forest and XGBoost |
| Customer insights | Rating-based word clouds; aspect-level sentiment analysis with pretrained DeBERTa |

The phrase and Word2Vec models used for classification are fitted only on the training partition. The test reviews are transformed using those fitted models to avoid leakage.

## Model performance

Results from the original notebook run on the held-out test set:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Random Forest | **61.79%** | 0.31 | 0.55 |
| XGBoost | 59.21% | **0.41** | **0.60** |

Random Forest achieved higher overall accuracy, while XGBoost provided a better balance across rating classes. Given the strong class imbalance, macro F1 was used to select XGBoost among the two compared models. Predicting adjacent ratings remains challenging.

### Topic modeling

Five LDA topics were interpreted as:

1. Product usability and operational problems
2. Cameras and accessories
3. TVs and peripherals
4. Audio systems
5. Computers and storage products

PCA explained approximately 20.22% of the total embedding variance using two components. The rating classes were not clearly separated in the projected space.

## AI customer review intelligence (ABSA)

The notebook also demonstrates a feature-level customer sentiment summary inspired by e-commerce review insights. It extracts aspect mentions using keywords and uses a pretrained [DeBERTa ABSA model](https://huggingface.co/yangheng/deberta-v3-base-absa-v1.1) to classify each sentence–keyword pair as positive, negative or neutral. Mentions are aggregated at the review–aspect level; conflicting positive and negative predictions are labeled mixed.

**Example: one electronics product**

- Average product rating in the sampled dataset: 4.57/5
- Reviews sampled for ABSA: 200
- Aspect matches classified: 145

| Feature | Positive sentiment | Relevant reviews |
|---|---:|---:|
| Ease of use | 100.00% | 7 |
| Price | 88.57% | 35 |
| Performance | 79.63% | 54 |

Percentages are calculated among reviews mentioning each feature, not all 200 reviews. No aspect with at least five relevant reviews met the configured negative threshold of 40%; this is not evidence that complaints were absent.

## Getting started

### Local environment / GitHub

1. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/mcetin34/Ecommerce-Review-Intelligence.git
   cd Ecommerce-Review-Intelligence
   python -m pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

2. Place `reviews_Electronics_5.json.gz` in the working directory, or set the `ELECTRONICS_REVIEWS_PATH` environment variable to its location. If no local copy is found, the notebook attempts to load the original dataset URL.
3. Open `Ecommerce_Review_Intelligence.ipynb` in Jupyter, Google Colab, or another compatible notebook environment. Run the cells in order.

### Kaggle

1. Import the notebook and attach a dataset containing `reviews_Electronics_5.json.gz`.
2. The notebook searches for that filename under `/kaggle/input`. If your file has a different location, set `ELECTRONICS_REVIEWS_PATH` to the exact file path before loading.
3. Enable internet access where needed for package installation, NLTK resources, the spaCy pipeline, and the Hugging Face model download, or provide those resources locally.
4. Run the notebook. A high-memory environment is recommended for the full 400,000-review workflow. ABSA uses a GPU if available and falls back to CPU.

The public notebook removes reviewer identifiers at load time, omits raw review examples and saved images, and retains numerical and aggregate results. Visualization code is retained. The detailed ABSA export excludes raw sentences, keywords and review identifiers.

## Repository contents

| File | Purpose |
|---|---|
| `Ecommerce_Review_Intelligence.ipynb` | Complete English-language analysis and modeling notebook |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project overview and usage instructions |

Running the ABSA export cells creates `aspect_sentiment_details.csv` and `aspect_sentiment_summary.csv` locally.

## Limitations and future work

- Rating labels are imbalanced, and adjacent ratings are difficult to distinguish.
- Mean Word2Vec embeddings do not capture every aspect of word order or sentence semantics.
- ABSA uses keyword-based aspect detection and a pretrained model, without an independently labeled validation set for this dataset.
- The ABSA demonstration covers one product and a limited sample; results should not be generalized to all products.
- Future work could evaluate contextual embeddings, hyperparameter tuning, more robust aspect extraction, and independent validation.

## License and attribution

The original project code is provided under the MIT License. The research dataset, NLP resources and pretrained models remain subject to their respective providers' terms and licenses.
