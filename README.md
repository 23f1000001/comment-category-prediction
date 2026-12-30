<div align="center">

# Comment Category Prediction

**Sorting 198,000 online comments into four categories with text features and gradient boosting.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-best%20model-02569B)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-top%2034%25-20BEFF?logo=kaggle&logoColor=white)

[**Results**](#results) · [**Approach**](#approach) · [**What I learned**](#what-i-learned) · [**Run it**](#run-it)

<br />

<img src="images/models.png" alt="Weighted F1 and accuracy for the four models; LightGBM leads at 0.912 F1" width="85%" />

</div>

> Individual project for Machine Learning Practice, IIT Madras BS in Data Science and Applications.
> **Grade: A.**

## Results

| Kaggle leaderboard | Score | Rank |
|---|---|---|
| Private (final) | **0.80928** | **920 of 2,744 (top 34%)** |
| Public | 0.81703 | 911 |

Scores on 39,600 comments held out for validation:

| Model | Weighted F1 | Accuracy |
|---|---|---|
| **LightGBM** | **0.912** | **0.910** |
| Average of LightGBM, logistic regression and SGD | 0.909 | 0.906 |
| Logistic regression | 0.891 | 0.885 |
| LinearSVC | 0.888 | 0.887 |
| SGD classifier | 0.884 | 0.883 |

### Where the model struggles

The classes are very uneven, and the rarest one is the hardest:

| Class | Share of comments | Precision | Recall | F1 |
|---|---|---|---|---|
| 0 | 57.7% | 0.98 | 0.94 | 0.96 |
| 2 | 31.5% | 0.88 | 0.89 | 0.88 |
| 1 | 8.0% | 0.72 | 0.83 | 0.77 |
| 3 | 2.8% | 0.59 | 0.69 | 0.64 |

Weighted F1 is high because it favours the big classes. Counting all four classes equally (macro F1) gives **0.814**,
which is close to the leaderboard score.

<img src="images/confusion.png" alt="Confusion matrices for LightGBM and LinearSVC" width="100%" />

## Approach

```mermaid
flowchart LR
    Text[Comment text] --> Clean[Clean] --> TFIDF[TF-IDF<br/>20k words and phrases<br/>10k character sequences]
    Meta[Votes, reactions, time] --> Scale[13 scaled features]
    TFIDF --> Select[Keep the best<br/>10,000 features]
    Scale --> Select
    Select --> Models[Compare models] --> Best[LightGBM]
```

- **Words and characters.** Character sequences still match when a word is misspelled, which is common in comments.
- **Scaling that ignores outliers.** A few comments have huge vote counts, so the scaler uses the median and middle range.
- **Balanced class weights.** Every model gives rare classes more weight during training.
- **A single model won.** Averaging three models scored lower than LightGBM alone, so I submitted LightGBM.

## What I learned

- **Pick the metric first.** Weighted F1 looked great while the rarest class was still at 0.64.
- **Split before fitting.** Here TF-IDF and feature selection saw the validation rows, so those scores may be slightly
  optimistic. Next time I'd put every step in a scikit-learn `Pipeline`, fitted on training data only.
- **More trees might help.** Validation loss was still improving when training stopped at 1,000 trees.

## Run it

The dataset belongs to the competition and isn't included here.

1. Open [`comment-category-prediction.ipynb`](comment-category-prediction.ipynb) on Kaggle.
2. Attach the "Comment Category Prediction Challenge" data.
3. Run all cells. The full run took about 75 minutes on CPU.

The notebook is saved with its original outputs, so you can read it without running anything.

---

Built by [Zuhair Khatib](https://www.linkedin.com/in/zuhair-khatib) between January and April 2026.
Notes and README edited with Claude Code; the model code and results are unchanged from the original run.
