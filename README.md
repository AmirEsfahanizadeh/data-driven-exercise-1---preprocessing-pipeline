Exercise 1 Report
Bank Marketing Dataset Preprocessing Pipeline
Student dataset: bank_dataset_student_810904023.csv
Generated outputs: processed_standard.csv, processed_minmax.csv,
cleaned_encoded_dataset.xlsx
1. Objective and task requirements
This document explains, block by block, the preprocessing algorithm implemented for
Exercise 1. The assignment requires four main steps: handle missing values with
justification (and create missing values if none exist), encode non-numeric variables using
suitable encoders, check for outliers and remove them only when appropriate, and finally
normalize features using both StandardScaler and MinMaxScaler.
2. Dataset understanding
The dataset contains 5,000 customer records and 16 columns, including a binary target
label y (deposit subscription: yes/no). Columns include a mix of numeric variables (age,
balance, duration, campaign, pdays, previous) and categorical variables (job, marital,
education, default, housing, loan, contact, poutcome, y). An additional column student_code
is an identifier for dataset assignment and is not a predictive feature.
3. Preprocessing pipeline overview
The implemented pipeline follows a standard supervised learning preparation flow:
1) Load and inspect the dataset.
2) Handle missing values (conditional, with statistical justification).
3) Drop identifier columns.
4) Encode categorical variables (LabelEncoder, OrdinalEncoder, OneHotEncoder) with
reasoning.
5) Outlier analysis and conditional removal (IQR rule) on continuous variables only.
6) Feature scaling using StandardScaler and MinMaxScaler.
7) Save processed outputs to CSV and Excel.
4. Code block explanations and justifications
4.1 Imports and library selection
pandas and numpy are used for tabular data handling and numerical operations. matplotlib
is used for optional visual diagnostics (boxplots). scikit-learn encoders and scalers are used because they provide consistent, reusable preprocessing steps aligned with typical machine
learning workflows.
4.2 Loading the dataset
The CSV file is loaded with pandas.read_csv. Immediately after loading, basic inspection is
performed (head, shape, info, describe, missing-value counts). This is required to justify
subsequent cleaning decisions based on dataset size, variable types, and data quality.
4.3 Dataset inspection outputs and how to validate them
Expected console outputs include:
• df.head(): shows first 5 rows to confirm columns and example values.
• df.shape: confirms number of rows/columns (here 5000×16 before cleaning).
• df.info(): confirms data types and non-null counts.
• df.describe(): summarizes numeric distributions; suspicious values (e.g., negative
duration) can indicate outliers.
• df.isnull().sum(): reports missing values per column to drive the imputation strategy.
4.4 Missing value strategy: conditional creation and imputation
The pipeline first checks total missing values. If there are no missing values, it creates
artificial missing values in a small fraction of rows for a few columns (as required by the
assignment) to demonstrate the imputation process. If missing values already exist, it skips
creation and proceeds directly to imputation.
Imputation is performed conditionally per column:
• Numeric columns: choose mean or median based on skewness. If |skewness| < 0.5
(roughly symmetric), mean is used because it minimizes squared error and is efficient for
near-normal data. If skewness is larger, median is used because it is robust to extreme
values and better preserves the central tendency under skew.
• Categorical columns: mode is used (most frequent category). This is the maximum-
likelihood single-value estimate under a multinomial model and avoids introducing artificial
ordering.
Validation: after imputation, df.isnull().sum().sum() should be 0. The report should include
a 'before' and 'after' missing-value table in the notebook/PDF output.
4.5 Dropping student_code identifier
student_code is dropped because it is an identifier constant per student dataset. Identifiers
typically have no causal relationship with the target and can mislead models, especially
tree-based models. Removing it improves generalization and avoids unintended leakage.
4.6 Encoding strategy for non-numeric variables
Machine learning models require numeric inputs. The pipeline uses different encoders
depending on feature semantics:
• Target label y: LabelEncoder converts {no, yes} to {0, 1}. This is appropriate because y is a binary label.
• Binary yes/no features (default, housing, loan): mapped to {0, 1}. If unknown values exist,
they are mapped to -1 to preserve information instead of forcing an arbitrary order.
• education: OrdinalEncoder is used because education has a natural order (primary <
secondary < tertiary). Unknown categories are encoded as -1 using handle_unknown to
keep the pipeline robust.
• Nominal features (job, marital, contact, poutcome): One-hot encoding is used because
these categories do not have a meaningful order. drop_first=True reduces redundancy and
avoids perfect multicollinearity in linear models.

Validation: after encoding, there should be no remaining object/string columns in the
feature matrix. The number of columns increases because one-hot encoding expands
categories into indicator variables.
4.7 Outlier analysis and conditional removal
The assignment requires checking for outliers first, and removing them only when justified.
The pipeline uses the IQR rule on continuous variables only:
IQR = Q3 − Q1, lower = Q1 − 1.5×IQR, upper = Q3 + 1.5×IQR.
Any observation outside [lower, upper] is flagged as a potential outlier.
Outlier removal is applied only to continuous numeric variables such as age, balance,
duration, campaign, pdays, and previous. It is not applied to y (target), education (encoded
category), or one-hot columns (0/1 indicators). This prevents valid categories from being
incorrectly removed.
Validation: report the number of rows before and after outlier removal. In the observed run,
rows reduced from 5000 to 4679, indicating moderate filtering. Optional boxplots after
cleaning visually confirm fewer extreme values.
4.8 Scaling and why two scalers are produced
Scaling makes numeric feature ranges comparable and helps many learning algorithms
converge or behave more consistently. Two scaling methods are applied to the final feature
matrix X (excluding y):
• StandardScaler: z = (x − mean) / std. Columns become approximately mean 0 and
standard deviation 1.
• MinMaxScaler: x' = (x − min) / (max − min). Columns are mapped to [0, 1].
Validation:
• In processed_minmax.csv, every feature value should lie in [0, 1]. Columns that are
constant will appear as all zeros.
• In processed_standard.csv, values can be negative or positive; each column should have
mean near 0 and standard deviation near 1.

4.9 Output files and submission-ready artifacts
The pipeline saves:
• processed_standard.csv: standardized feature matrix.
• processed_minmax.csv: min-max normalized feature matrix.
• cleaned_encoded_dataset.xlsx: full cleaned dataset including y for reporting (Excel format
required by the assignment).
• processed_standard.xlsx and processed_minmax.xlsx: Excel copies of the scaled feature
matrices.
5. Common pitfalls and how this pipeline avoids them
1) Imputing only when missing values exist: handled via a conditional check and re-
validation.
2) Using inappropriate outlier removal on encoded categories: avoided by restricting outlier
checks to continuous columns.
3) Keeping identifier columns: student_code removed.
4) Leaving text columns after encoding: verified by checking remaining dtypes.
5) Saving only CSV when Excel is required: Excel export included (requires openpyxl).
6. Reproducibility notes
To ensure reproducibility, set a random seed when creating artificial missing values. Excel
export requires the openpyxl package. All preprocessing steps should be run in the
documented order, because encoding changes column types and names, and outlier removal
should occur before scaling.
Appendix: Suggested notebook structure
For a clean submission, keep each major stage in its own notebook section: Data
loading/inspection, missing handling, encoding, outlier analysis, scaling, saving outputs.
Include printed summaries before and after each transformation to demonstrate
correctness.
