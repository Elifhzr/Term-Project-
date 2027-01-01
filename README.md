# Term-Project-
SE309 TERM PROJECT
# Predicting Heart Failure After a Heart Attack: A Fairness Audit of a Clinical Model

**Course:** AI and Data Science for Innovation in Health Science
**Instructor:** Dr. Öğr. Üyesi Selma Güzel

## Presentation Video

[Watch the presentation video](https://drive.google.com/drive/folders/1JJ4wIHGvDpLnzELe3koDFYJNup_wJvIf)

## Team Members and Contributions

| Name | Student number | GitHub username | Contribution |
|---|---|---|---|
| Gizem Zeynep Söyük | 220205048 | Mystery-017 | **Part 1 – Data preparation:** loading the UCI dataset, combining the blood pressure columns, selecting the features and target, checking missing values |
| Betül Büyükyiğen | 220205018 | betulbk57 | **Part 2 – Machine learning:** building the Logistic Regression and Random Forest pipelines, 5-fold cross-validation, calculating the overall metrics |
| Elif Su Hazar | 220205047 | Elifhzr | **Part 3 – Fairness audit:** evaluating both models by sex and age group, comparison graphs |
| Ceyda Kasap | 220205046 | cydkspp | **Part 4 – Model evaluation:** confusion matrices, examining correct and incorrect predictions |

## What the Project Does

This project predicts whether a patient who had a heart attack (myocardial infarction) has chronic heart failure. It compares two machine learning models. It then checks whether each model performs similarly for women, men, patients under 65 and patients aged 65 and over.

The second step matters because a model can look good on average and still miss more sick patients in one group than in another.

## Repository Contents

| File | Description |
|---|---|
| [Google Colab](https://colab.research.google.com/drive/1J93eqAgM9geVcLkuxMHeV6YWY94mGmCq) | Google Colab notebook with all the code, tables and graphs |
| `README.md` | Project description, instructions and report |

## How to Run the Notebook

1. Download `Clinical_Fairness_Audit.ipynb` from this repository.
2. Open [Google Colab](https://colab.research.google.com/drive/1J93eqAgM9geVcLkuxMHeV6YWY94mGmCq), then choose **File → Upload notebook** and select the file.
3. Choose **Runtime → Run all**.

An internet connection is needed. The first code cell installs `ucimlrepo`, and the dataset is then downloaded automatically from UCI, so no data file has to be uploaded. The other libraries used are `pandas`, `matplotlib` and `scikit-learn`, which are already available in Colab.

---

# Project Report

## 1. Dataset

We used the [Myocardial Infarction Complications](https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications) dataset from the UCI Machine Learning Repository (ID 579). It contains 1,700 patients and 111 features, and is shared under the CC BY 4.0 license.

**Target:** `ZSN`, chronic heart failure (0 = no, 1 = yes).

We selected seven inputs:

| Feature | Meaning |
|---|---|
| `AGE` | Age of the patient |
| `SEX` | 0 = female, 1 = male |
| `systolic_bp` | Systolic blood pressure (mmHg) |
| `diastolic_bp` | Diastolic blood pressure (mmHg) |
| `GB` | Essential hypertension (0 = none, 1–3 = stage) |
| `endocr_01` | Diabetes in the medical history (0 = no, 1 = yes) |
| `INF_ANAM` | Number of previous heart attacks (3 = three or more) |

## 2. Method

**Data preparation.** For blood pressure we used the intensive care unit measurements (`S_AD_ORIT`, `D_AD_ORIT`). When these were missing, we used the emergency cardiology team's measurements (`S_AD_KBRIG`, `D_AD_KBRIG`). Any values still missing were filled with the median. This step is inside the model pipeline, so the median is learned only from the training folds.

**Models.**

- **Logistic Regression:** median imputation, standardization, balanced class weights, up to 1,000 iterations.
- **Random Forest:** median imputation, 300 trees, maximum depth of 5, balanced class weights.

We used balanced class weights so that the models do not ignore the smaller class.

**Validation.** We used stratified 5-fold cross-validation with shuffling and a random state of 42. Each patient's probability comes from a model that did not see that patient during training. Patients with a probability of 0.5 or higher were classified as positive.

**Metrics.**

- **AUC:** how well the model ranks positive patients above negative ones.
- **Accuracy:** the share of all predictions that are correct.
- **Recall:** the share of patients with heart failure that the model finds.
- **Precision:** the share of positive predictions that are correct.
- **False positive rate:** the share of patients without heart failure who are wrongly flagged.

**Fairness audit.** We calculated the same metrics separately for female, male, under 65, and 65 and above patients. We compared recall, false positive rate and AUC between the groups. A large difference in recall would mean that the model misses heart failure more often in one group.

## 3. Results

<!-- Run the notebook, copy the output of the LAST cell and paste it here instead of this line. -->
**[## 3. Results

- **Cohort summary:** 1,700 patients, overall positive case rate (`ZSN = 1`) of 0.232. Missing values: `AGE` (8), `SEX` (0), `systolic_bp` (228), `diastolic_bp` (228), `GB` (9), `endocr_01` (11), `INF_ANAM` (4). Note that 8 patients with missing `AGE` are excluded from the age-group slices (`992 + 700 = 1,692`).

### Overall Results (5-Fold Stratified Cross-Validation, Threshold = 0.5)

| Model | n | positive_rate | AUC | accuracy | recall | precision | false_positive_rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 1700 | 0.232 | 0.611 | 0.598 | 0.530 | 0.296 | 0.381 |
| Random Forest | 1700 | 0.232 | 0.596 | 0.595 | 0.508 | 0.288 | 0.378 |

### Logistic Regression: Group Results

| Group | n | positive_rate | AUC | accuracy | recall | precision | false_positive_rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Female | 635 | 0.285 | 0.588 | 0.439 | 0.801 | 0.312 | 0.705 |
| Male | 1065 | 0.200 | 0.596 | 0.693 | 0.300 | 0.264 | 0.209 |
| Under 65 | 992 | 0.190 | 0.585 | 0.746 | 0.223 | 0.284 | 0.132 |
| 65 and above | 700 | 0.291 | 0.556 | 0.387 | 0.819 | 0.299 | 0.790 |

### Random Forest: Group Results

| Group | n | positive_rate | AUC | accuracy | recall | precision | false_positive_rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Female | 635 | 0.285 | 0.539 | 0.430 | 0.713 | 0.294 | 0.683 |
| Male | 1065 | 0.200 | 0.595 | 0.694 | 0.333 | 0.278 | 0.216 |
| Under 65 | 992 | 0.190 | 0.567 | 0.738 | 0.218 | 0.266 | 0.141 |
| 65 and above | 700 | 0.291 | 0.513 | 0.391 | 0.775 | 0.294 | 0.766 |]**

## 4. Conclusion

**
[Logistic Regression achieved a higher overall AUC than Random Forest (0.611 vs. 0.596). Recall differed sharply by sex, with women showing much higher recall than men (0.801 vs. 0.300 for Logistic Regression; 0.713 vs. 0.333 for Random Forest). Age disparities were similarly pronounced, as patients aged 65 and above had much higher recall than those under 65 (0.819 vs. 0.223 for Logistic Regression; 0.775 vs. 0.218 for Random Forest). Therefore, neither model performs similarly across all groups at the 0.5 threshold, indicating substantial fairness gaps.]**

## 5. Limitations

- We used only 7 of the 111 available features, so other useful clinical information is not included.
- The results come from a single dataset and were not tested on patients from another source.
- We used one fixed threshold (0.5). A different threshold would change recall and the false positive rate.
- We measured differences between groups but did not apply a method to reduce them, and we did not test whether the differences are statistically significant.
- This is a student project and must not be used for medical decisions.

## Reference

Golovenkin, S.E., Shulman, V.A., Rossiev, D.A., Shesternya, P.A., Nikulina, S.Yu., Orlova, Yu.V., & Voino-Yasenetsky, V.F. (2020). *Myocardial infarction complications* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C53P5M
