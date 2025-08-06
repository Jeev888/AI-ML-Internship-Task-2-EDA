# AI & ML INTERNSHIP - Task 2: Exploratory Data Analysis (EDA) on Titanic Dataset

This repository contains the solution for Task 2 of the AI & ML internship, focusing on **Exploratory Data Analysis (EDA)** using the classic Titanic dataset. The goal is to understand the dataset's characteristics, identify patterns, and uncover insights through statistical summaries and visualizations.

---

## 1. Objective

The primary objective of this task was to learn and apply fundamental EDA techniques to:
* **Generate summary statistics** (mean, median, standard deviation, etc.) for both numerical and categorical features.
* **Create various visualizations** (histograms, boxplots, count plots, bar plots, correlation matrix, pairplots) for different feature types .
* **Identify patterns, trends, and anomalies** within the data .
* **Make basic feature-level inferences** from the visual and statistical analyses .
* Understand the **purpose and role of EDA** in a machine learning workflow.

---

## 2. Dataset

* **Dataset Name:** Titanic Dataset
* **Source:** The dataset was downloaded programmatically using `kagglehub`.
* **File:** `Titanic-Dataset.csv`

---

## 3. Tools & Libraries

The following Python libraries were utilized for this EDA task:
* **Pandas:** For efficient data loading, manipulation, and analysis .
* **NumPy:** For numerical operations (often used implicitly by Pandas) .
* **Matplotlib:** A foundational library for creating static, interactive, and animated visualizations .
* **Seaborn:** A high-level data visualization library based on Matplotlib, used for creating attractive and informative statistical graphics .

---

## 4. Project Workflow

The EDA process was conducted systematically, focusing on understanding the raw data. Each major step is documented in the accompanying Jupyter Notebook.

### 4.1. Data Loading and Initial Inspection

* The dataset was loaded into a Pandas DataFrame.
* Initial methods like `df.head()` and `df.info()` were used to get a first glance at the data, including its shape, column names, data types, and the presence of non-null values.
* **Observation:** This step immediately highlighted missing values in `Age`, `Cabin`, and `Embarked` . `Cabin` had a very high percentage of missing values, suggesting it might be considered for removal in a preprocessing stage.

### 4.2. Generating Summary Statistics

* Descriptive statistics were generated for **numerical features** using `df.describe()` to understand central tendency (mean, median), spread (standard deviation, min/max, quartiles), and potential outliers .
* `df.describe(include='object')` was used to get summary statistics for **categorical (object) features**, showing counts, unique values, top occurring value, and its frequency .
* **Inference:** Numerical statistics confirmed the presence of wide ranges in `Fare` and identified the average age. Categorical statistics showed the distribution of genders, passenger classes, and embarkation ports.

### 4.3. Comprehensive Data Visualization and Analysis

This section involved creating various plots to visually explore the data and uncover patterns.

#### A. Analyzing Numerical Features (Histograms & Boxplots)

* **Histograms:** Created for all numerical columns to visualize their **distribution**.
    
    * **Inference:**
        * `Age`: Shows a distribution skewed slightly to the right, with a peak around 20-40 years, indicating a younger passenger demographic.
        * `Fare`: Highly right-skewed, with most passengers paying low fares. This suggests a few passengers paid significantly higher fares.
        * `SibSp` and `Parch`: Both are heavily skewed towards zero, meaning most passengers traveled alone or with very few family members.
        * `Survived`: Clearly shows more non-survivors (0) than survivors (1), indicating a class imbalance in the target variable.
        * `Pclass`: Shows that 3rd class had the highest number of passengers.

* **Boxplots:** Generated for `Age`, `Fare`, `SibSp`, and `Parch` to visualize their **spread** and explicitly identify **outliers**.
    
    * **Inference:**
        * `Age`: Displays several outliers for very old passengers.
        * `Fare`: Shows a large number of outliers on the higher end, confirming the existence of very expensive tickets.
        * `SibSp` and `Parch`: Indicate outliers for passengers traveling with unusually large numbers of siblings/spouses or parents/children.

#### B. Analyzing Categorical Features (Count Plots & Bar Plots)

* **Count Plots:** Used for `Sex`, `Pclass`, and `Embarked` to show the **frequency** of each category.
    
    * **Inference:**
        * `Sex`: There were significantly more male passengers than female passengers.
        * `Pclass`: The majority of passengers were in 3rd class, followed by 1st, then 2nd.
        * `Embarked`: Most passengers embarked from 'S' (Southampton).

* **Bar Plots:** Used to visualize the **survival rate** (mean of `Survived`) across different categories of `Sex`, `Pclass`, and `Embarked`.
    
    * **Inference:**
        * `Sex`: A stark difference is observed, with females having a much higher survival rate than males.
        * `Pclass`: Survival rate decreases significantly from 1st class to 3rd class, indicating that passenger class was a strong predictor of survival.
        * `Embarked`: Passengers embarking from 'C' (Cherbourg) had a slightly higher survival rate compared to 'Q' (Queenstown) and 'S' (Southampton).

#### C. Analyzing Relationships and Correlation (Correlation Matrix & Pairplot)

* **Correlation Matrix:** A heatmap displaying the **linear correlation coefficients** between numerical features and the `Survived` target variable.
    
    * **Inference:**
        * `Fare` has a positive correlation with `Survived` (~0.26), suggesting higher fares are associated with higher survival rates.
        * `Pclass` has a negative correlation with `Survived` (~-0.34), indicating that lower passenger classes (higher `Pclass` number) are associated with lower survival rates. This confirms the bar plot findings.
        * `SibSp` and `Parch` show a moderate positive correlation (~0.41), implying that people traveling with siblings/spouses were also likely to have parents/children.
        * `Age` shows a very weak negative correlation with `Survived` (~-0.077), which is less significant than `Sex` or `Pclass`.

* **Pairplot:** A grid of scatter plots showing pairwise relationships between numerical features, with points colored by `Survived` status. Diagonal plots show individual feature distributions.
    
    * **Inference:**
        * **Survival by Age & Fare:** Higher density of orange (survivors) dots in the upper `Fare` ranges and among younger `Age` groups, reinforcing that wealth and age (especially being a child) played a role in survival.
        * **Family Size and Survival:** Passengers with `SibSp` or `Parch` values of 1 or 2 seem to have a better chance of survival than those traveling alone or in very large groups. This suggests a "sweet spot" for family size.
        * **Multicollinearity:** The scatter plot between `SibSp` and `Parch` shows a positive relationship, indicating some multicollinearity. This is a potential issue for linear models but less so for tree-based models.

---

## 5. Key Inferences & Insights from EDA

Through this comprehensive EDA, several key insights about the Titanic dataset were gained:
* **Missing Data:** `Age`, `Cabin`, and `Embarked` had missing values, with `Cabin` being largely incomplete.
* **Class Imbalance:** The `Survived` target variable is imbalanced, with more non-survivors than survivors.
* **Skewed Distributions:** `Fare`, `SibSp`, and `Parch` are heavily right-skewed, indicating the presence of outliers.
* **Outliers:** All numerical columns (`Age`, `Fare`, `SibSp`, `Parch`) contain outliers, which would need careful handling in a preprocessing phase.
* **Strong Predictors of Survival:**
    * **`Sex`:** Females had a significantly higher survival rate.
    * **`Pclass`:** Higher passenger classes (1st class) had much higher survival rates.
    * **`Fare`:** Higher fares correlated with higher survival rates.
* **Family Size Impact:** Passengers with small family sizes (`SibSp` or `Parch` of 1-2) seemed to have better survival chances than those alone or in very large families.
* **Multicollinearity:** `SibSp` and `Parch` are correlated, which is important to note for model selection.

---

## 6. Conclusion

This EDA provides a solid foundation for further machine learning tasks. By understanding the data's distributions, relationships, and potential issues, we can make informed decisions about feature engineering, preprocessing, and model selection to build a robust predictive model for Titanic survival.

