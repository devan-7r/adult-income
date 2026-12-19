# Adult Income Model Tuning and Error Analysis

This project compares a baseline and tuned model for predicting whether a person’s recorded income exceeds $50,000, using the Adult dataset from OpenML. The dataset is based on 1994 U.S. Census data ([UCI dataset description](https://archive.ics.uci.edu/dataset/2/adult)).

## Method

The notebook uses a stratified 80/20 train/test split. It builds a scikit-learn pipeline that imputes missing values, scales numeric features, encodes categorical features, and fits logistic regression.

Sex and race are excluded from model inputs and retained separately for error analysis. The census sampling weight (`fnlwgt`) is also excluded. The baseline is compared with a tuned logistic regression using 5-fold stratified cross-validation and balanced accuracy. Tuning searches values of `C` and `class_weight`.

## Results

Mean cross-validation balanced accuracy:

- Baseline: **0.762**
- Tuned: **0.820**

On the held-out test set:

- Balanced accuracy: **0.762 baseline**, **0.818 tuned**
- Accuracy: **0.853 baseline**, **0.804 tuned**

The tuned model improved balanced accuracy but reduced ordinary accuracy. Its test errors included 1,552 false positives and 362 false negatives. Error rates also varied across sex, race, and age groups; the notebook reports the group counts and class-specific error rates.

## Recommendation and limitations

Do not use this model to make decisions about individuals. It uses historical data and shows differing error rates across groups. The results are descriptive for one test split and do not establish why group differences occur.

This notebook is an educational model comparison, not a validated system for current income decisions.

## How to run

Open `adult-income-model-tuning.ipynb` in Google Colab and choose **Runtime → Run all**. The notebook downloads the dataset from OpenML on its first run, so an internet connection is required.
