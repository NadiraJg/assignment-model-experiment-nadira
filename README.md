# AI Model Experiment & Evaluation

**Nadira Jagiswara — AI Engineering Bootcamp**

## 1. Problem Statement

An e-commerce product team needs a feature that automatically classifies customer review sentiment. This experiment compares a traditional Logistic Regression model with the Gemini AI API using predictions on the same test set.

- **Objective:** determine which approach is suitable for further development in sentiment classification.
- **Target:** two labels, `positif` (satisfied customers) and `negatif` (dissatisfied customers).
- **Assumptions:** the dataset labels are correct, and the review text contains enough information to identify sentiment.
- **Limitations:** binary sentiment classification of Indonesian-language reviews only; neutral sentiment, mixed sentiment, and individual product aspects are not covered.

## 2. Dataset

The provided assignment dataset contains 200 rows and four columns: `review_id`, `product_name`, `review_text`, and `sentiment`. The model input is `review_text`, and the target is `sentiment`.

Original class distribution: 110 positive and 90 negative reviews.

There are 160 duplicate text rows, leaving 40 unique review texts. In this experiment, all 200 rows are used without removing duplicates (the original CSV is unchanged). The data is divided into 160 training rows and 40 test rows using an 80:20 stratified split with `random_state=42`. The test set consists of 22 positive and 18 negative reviews and is used by both approaches.

## 3. Experiment

### Traditional ML Model

1. Use TF-IDF to convert text into numerical vectors.
2. Fit the vectorizer on the training set only and transform the test set using the same vectorizer.
3. Train Logistic Regression with `max_iter=1000` and `random_state=42`.
4. Predict the sentiment of the test set.

### Gemini AI API

- Requested model: `gemini-3.5-flash-lite`.
- Zero-shot prompt: instructions to choose between positive and negative sentiment without labeled examples. The original Indonesian prompt is retained for reproducibility.
- Temperature: 0.2, to reduce response variation.
- Gemini receives only the test review text, not the actual labels, and is not trained on the training set.
- Responses are converted to lowercase and stripped of quotation marks and whitespace; other labels are rejected.

## 4. Evaluation and Comparison

Precision, recall, and F1 are reported using macro averaging so both classes receive equal weight. All metrics range from 0 to 1.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Gemini API | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

![Model comparison](documentation/model_comparison_summary.png)

### Confusion Matrix — Logistic Regression

| Actual / Predicted | Negative | Positive |
| --- | ---: | ---: |
| Negative | 18 | 0 |
| Positive | 0 | 22 |

![Traditional model confusion matrix](documentation/confusion_matrix_classic.png)

Accuracy of 100.0% means that all 40 reviews in the test set were predicted correctly. Macro precision of 100.0% represents the average correctness of predictions across both classes. Macro recall of 100.0% represents the average proportion of actual reviews correctly identified across both classes. Macro F1 of 100.0% summarizes the balance between precision and recall.

**Misclassified reviews:**

No reviews were misclassified in this test set.

### Confusion Matrix — Gemini

| Actual / Predicted | Negative | Positive |
| --- | ---: | ---: |
| Negative | 18 | 0 |
| Positive | 0 | 22 |

![Gemini confusion matrix](documentation/confusion_matrix_gemini.png)

Accuracy of 100.0% means that all 40 reviews in the test set were predicted correctly. Macro precision of 100.0% indicates that all predictions for both classes were correct. Macro recall of 100.0% indicates that all actual reviews from both classes were correctly identified. Macro F1 of 100.0% indicates perfect precision and recall on this test set.

**Misclassified reviews:**

No reviews were misclassified in this test set.

The rows of a confusion matrix represent the actual labels, while the columns represent the predicted labels. Values on the diagonal are correct predictions. The original dataset labels `negatif` and `positif` mean Negative and Positive, respectively.

## 5. Trade-off Analysis and Limitations

**Performance:** Both models achieved the same macro F1 score of 1.0000 on the test set. Their accuracy, macro precision, and macro recall were also equal (100%). However, these results are not sufficient to conclude that both models generalize equally well to new reviews.

| Aspect | Logistic Regression | Gemini API |
| --- | --- | --- |
| Implementation | TF-IDF, training, and labeled data | Prompt, without local training |
| Processing time | Preprocessing + training: 0.0446 seconds; prediction: 0.0010 seconds | Total API loop: 161.8980 seconds |
| Cost | No API fee per review, but requires local computing resources | Potential API usage or token-based costs |
| Operation | Can run offline after installation | Requires an internet connection, API key, and available quota |
| Limitations | Simple word representation; may struggle with negation, sarcasm, and unfamiliar vocabulary | Responses may be invalid, inconsistent, or interrupted by API failures; review data is sent to an external service |

The times above were recorded during one notebook execution. The preprocessing and training measurement may include time between cells; the API time includes network delays, pauses between requests, and retries. During the Gemini run, an HTTP 429 error occurred and was successfully handled through a retry. Therefore, these measurements are not a direct comparison of inference time alone. Actual API costs were not calculated because they depend on the model, token usage, and service plan.

**Dataset limitations:** The test set contains 40 rows with 26 unique review texts. Based on the same split (`random_state=42`), 25 unique texts appear in both training and test sets; 39 out of 40 test rows have text identical to a review in the training set. This creates a risk of data leakage and may make the traditional model's evaluation overly optimistic. One incorrect prediction changes accuracy by 2.5 percentage points. The reviews contain relatively simple sentences, so high scores do not guarantee performance on new, ambiguous, or informal reviews. Further evaluation requires a test set with no overlapping review texts and more diverse reviews.

## 6. Recommended Technical Approach

Logistic Regression is suitable as a production baseline because it achieves the same macro F1 score as Gemini on the test set, supports local inference, and does not require an API fee per review. In this experiment, its local processing time was also much shorter than Gemini's total API time. However, because duplicate review texts appear in both the training and test sets, the model should be validated again on a fully separate and more diverse test set before deployment. Gemini can be considered as an alternative when more complex contextual understanding is required.

## 7. How to Run the Project

1. Extract or clone the repository, then open a terminal in the project folder. Use Python 3.10 or newer.
2. Create a virtual environment and install the required libraries:

   ```bash
   python -m venv .venv
   ```

   Windows (PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

3. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
4. Install and launch Jupyter Notebook from the same environment if it is not already installed:

   ```bash
   python -m pip install notebook
   python -m notebook
   ```

5. Open `assignment2.ipynb`, select the Python kernel from `.venv`, and click **Run All**. Enter the API key when prompted by `getpass()`. The model is `gemini-3.5-flash-lite`; ensure the model is available for your account and that your Gemini quota is sufficient. Do not upload your API key or `.env` file to GitHub.
6. After Gemini successfully predicts the entire test set, the notebook saves the tables, predictions, and confusion matrices in the `documentation/` folder. This README is manually updated based on the experiment results.
7. Save the notebook with its outputs and commit the project files (except `.env` and the virtual environment) to GitHub.

## 8. Project Structure

```text
assignment2-AIModelExperiment/
├── customer_reviews_sentiment.csv
├── assignment2.ipynb
├── documentation/
│   ├── predictions.csv
│   ├── model_comparison.csv
│   ├── model_comparison_summary.png
│   ├── confusion_matrix_classic.png
│   └── confusion_matrix_gemini.png
├── report.py (optional; not used by the notebook)
├── README.md
├── requirements.txt
├── .env.example (optional)
└── .gitignore
```
