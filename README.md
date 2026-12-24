# Cognifyz Data Science Internship — Restaurant Data Analysis

An end-to-end data science project analyzing a global restaurant dataset (**9,551 restaurants, 21 attributes**) as part of the **Cognifyz Technologies Data Science Internship**. Across three progressive levels (9 Jupyter notebooks), this project covers data preprocessing, descriptive and geospatial analysis, service and pricing evaluations, feature engineering, predictive modeling, customer preference mining, and visual storytelling.

> **Author:** Dushyant Pratap Singh Parmar  
> **Organization:** Cognifyz Technologies  
> **Domain:** Data Science  
> **Full Report:** [Final Project Summary Report.pdf](Final%20Project%20Summary%20Report.pdf)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Findings](#key-findings)
- [Dataset Summary](#dataset-summary)
- [Project Structure](#project-structure)
- [Tasks & Notebooks Breakdown](#tasks--notebooks-breakdown)
- [Predictive Modeling Results](#predictive-modeling-results)
- [Visualizations](#visualizations)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Future Improvements](#future-improvements)

---

## Project Overview

This repository organizes the internship work into three structured levels:

1. **Level 1 — Exploration & Spatial Foundations:** Data quality auditing, encoding cleanup, descriptive statistics, market/cuisine breakdowns, and interactive geospatial mapping.
2. **Level 2 — Service, Pricing & Feature Engineering:** Table booking and online delivery adoption analysis, price tier evaluation, rating color segmentation, text-length feature extraction, and binary categorical encoding.
3. **Level 3 — Modeling, Preferences & Visualization:** Regression modeling to predict `Aggregate rating` (avoiding target leakage), multi-cuisine popularity vs. quality analysis, and consolidated visualization dashboards.

---

## Key Findings

- **Data Quality & Target Imbalance:** Only **9 missing values** exist across the entire dataset (all in `Cuisines`, `~0.09%`) with **0 duplicate rows**. However, **2,148 restaurants (~22.5%)** are unrated (`Aggregate rating = 0.0`). Among rated restaurants, scores follow an approximately normal distribution centered between **3.0 and 3.7**.
- **Market Concentration:** **India (Country Code `1`)** accounts for **90.59%** (`8,652`) of all listings, dominated by **New Delhi (`5,473`)**, **Gurgaon (`1,118`)**, and **Noida (`1,080`)**.
- **Weak Coordinate Correlation:** Raw geographic coordinates show near-zero linear correlation with `Aggregate rating` (`Latitude`: `0.0005`, `Longitude`: `-0.1168`), indicating that regional dining ecosystems, pricing tiers, and customer engagement matter more than coordinates alone.
- **Service Availability:**
  - **Table booking:** Offered by **12.12%** (`1,158`) of restaurants, which average **3.44** vs. **2.56** for those without (`+0.88` gap).
  - **Online delivery:** Offered by **25.66%** of restaurants overall, peaking in mid-range tiers — Price Range 2 (**41.31%**) and Price Range 3 (**29.19%**) — and dropping in budget (**15.77%**) and fine-dining (**9.04%**) segments.
- **Pricing & Ratings:** Budget and mid-range venues dominate (`Price Range 1`: **46.53%**, `Price Range 2`: **32.59%**), while average ratings climb steadily with price tier (`1`: **2.00**, `2`: **2.94**, `3`: **3.68**, `4`: **3.82**).
- **Popularity vs. Quality in Cuisines:** High-volume staples (**North Indian**: `595,981` votes, **Chinese**: `364,351` votes) lead in total customer votes due to broad availability. Among cuisines with at least **50 restaurants**, specialty/international categories lead average ratings, topped by **Sandwich (`4.07`)**, **Steak (`3.99`)**, **Sushi (`3.97`)**, **Mediterranean (`3.95`)**, and **Indian (`3.92`)**.
- **Best Predictive Model:** **Random Forest Regressor** achieved **R² = `0.9508`** (`MAE = 0.2178`, `RMSE = 0.3348`), vastly outperforming Linear Regression (**R² = `0.2667`**) by capturing non-linear patterns (especially the threshold separating unrated `0`-vote listings from rated venues).

---

## Dataset Summary

- **File:** [`Dataset/Dataset.csv`](Dataset/Dataset.csv)
- **Dimensions:** `9,551` rows × `21` columns (`3 float64`, `5 int64`, `13 object`)
- **Coverage:** `15` country codes, `141` cities, `7,446` unique restaurant names, `1,825` cuisine combinations (`145` individual cuisines after splitting), `12` currencies
- **Columns:** `Restaurant ID`, `Restaurant Name`, `Country Code`, `City`, `Address`, `Locality`, `Locality Verbose`, `Longitude`, `Latitude`, `Cuisines`, `Average Cost for two`, `Currency`, `Has Table booking`, `Has Online delivery`, `Is delivering now`, `Switch to order menu` *(constant single value)*, `Price range`, `Aggregate rating`, `Rating color`, `Rating text`, `Votes`

| Metric | Mean | Median | Std Dev | Min | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Average Cost for two` | 1,199.21 | 400.00 | 16,121.18 | 0 | 800,000 |
| `Price range` | 1.80 | 2.00 | 0.91 | 1 | 4 |
| `Aggregate rating` | 2.67 | 3.20 | 1.52 | 0.0 | 4.9 |
| `Votes` | 156.91 | 31.00 | 430.17 | 0 | 10,934 |

---

## Project Structure

```text
Cognifyz_Data_Science_Internship-Dushyant_Pratap_Singh_Parmar/
├── Dataset/
│   └── Dataset.csv
├── Level_1/
│   ├── Task_1_EDA_Preprocessing.ipynb
│   ├── Task_2_Descriptive_Analysis.ipynb
│   └── Task_3_Geospatial_Analysis.ipynb
├── Level_2/
│   ├── Task_1_Table_Booking_Delivery.ipynb
│   ├── Task_2_Price_Range_Analysis.ipynb
│   └── Task_3_Feature_Engineering.ipynb
├── Level_3/
│   ├── Task_1_Predictive_Modeling.ipynb
│   ├── Task_2_Customer_Preference.ipynb
│   └── Task_3_Data_Visualization.ipynb
├── Visuals/
│   ├── Aggregate Rating Distribution.png
│   ├── Aggregate Rating.png
│   ├── Average Aggregate Rating by Price.png
│   ├── Cities by Number of Restaurants.png
│   ├── Count by Rating Category.png
│   ├── High Rated Cuisines.png
│   ├── Ratings by Cities & Cuisines.png
│   └── Top Cuisines.png
├── Final Project Summary Report.pdf
└── README.md
```

---

## Tasks & Notebooks Breakdown

### Level 1 — EDA, Descriptive & Geospatial Analysis

| Notebook | Focus & Highlights |
| :--- | :--- |
| [Task_1_EDA_Preprocessing.ipynb](Level_1/Task_1_EDA_Preprocessing.ipynb) | Inspects schema, data types, unique counts, and duplicates (`0`); visualizes nulls and drops the `9` rows missing `Cuisines` (`9,542` remaining); fixes Unicode replacement characters (`\ufffd`) in `City` (`Brasilia`, `São Paulo`, `Istanbul`) and `Currency` (`Pounds`); analyzes `Aggregate rating` and `Rating text` distributions. |
| [Task_2_Descriptive_Analysis.ipynb](Level_1/Task_2_Descriptive_Analysis.ipynb) | Computes mean, median, and dispersion across numeric columns (highlighting right-skewness in `Votes` and `Average Cost for two`); evaluates `Country Code` distribution; plots the top 10 cities (`New Delhi`, `Gurgaon`, `Noida`, …) and top 10 cuisines after splitting multi-cuisine strings (`North Indian`, `Chinese`, `Fast Food`, …). |
| [Task_3_Geospatial_Analysis.ipynb](Level_1/Task_3_Geospatial_Analysis.ipynb) | Plots global restaurant coordinates with Matplotlib and builds an interactive Folium map (500-restaurant random sample, `random_state=42`); computes country share percentages, correlation between `Latitude`/`Longitude` and `Aggregate rating`, and average ratings across the top 10 cities (`Lucknow`: `4.20`, `Guwahati`: `4.19`, `Ahmedabad`: `4.16`). |

### Level 2 — Service Availability, Pricing & Feature Engineering

| Notebook | Focus & Highlights |
| :--- | :--- |
| [Task_1_Table_Booking_Delivery.ipynb](Level_2/Task_1_Table_Booking_Delivery.ipynb) | Measures adoption of table booking (`12.12%`) and online delivery (`25.66%`); compares average ratings by table booking (`3.44` vs. `2.56`); builds a stacked bar chart of online delivery adoption across `Price range` `1`–`4`. |
| [Task_2_Price_Range_Analysis.ipynb](Level_2/Task_2_Price_Range_Analysis.ipynb) | Analyzes restaurant counts and mean/median ratings across price tiers (`1`: `2.00`, `2`: `2.94`, `3`: `3.68`, `4`: `3.82`); maps `Rating color` ranges (`Dark Green` `4.5–4.9` averaging `4.66` down to `White` `0.00`) and cross-tabulates colors across price ranges. |
| [Task_3_Feature_Engineering.ipynb](Level_2/Task_3_Feature_Engineering.ipynb) | Creates `Restaurant Name Length` (mean `15.16`, max `54`), `Address Length` (mean `53.54`, max `132`), and `Cuisine Count` (mean `2.06`, max `8`); encodes `Has Table booking_Encoded` and `Has Online delivery_Encoded` (`Yes` → `1`, `No` → `0`); verifies `0` missing values across all new features. |

### Level 3 — Predictive Modeling, Customer Preferences & Visualization

| Notebook | Focus & Highlights |
| :--- | :--- |
| [Task_1_Predictive_Modeling.ipynb](Level_3/Task_1_Predictive_Modeling.ipynb) | Trains `LinearRegression`, `DecisionTreeRegressor`, and `RandomForestRegressor` on 8 features (excluding leaky target proxies `Rating color` and `Rating text`) with an 80/20 split (`7,640` train / `1,911` test, `random_state=42`); compares MAE, RMSE, and R² and plots Random Forest feature importances. |
| [Task_2_Customer_Preference.ipynb](Level_3/Task_2_Customer_Preference.ipynb) | Explodes comma-separated `Cuisines` into `19,710` restaurant–cuisine pairs (`145` unique cuisines); ranks cuisines by total customer votes (`North Indian`, `Chinese`, `Italian`, `Continental`, `Fast Food`) and identifies the top 10 highest-rated cuisines with `>= 50` restaurants. |
| [Task_3_Data_Visualization.ipynb](Level_3/Task_3_Data_Visualization.ipynb) | Produces summary visuals comparing the overall vs. rated-only rating distribution, average ratings across top 10 cities and cuisines, box plots of ratings by `Price range` and `Has Online delivery`, and a `Votes` vs. `Aggregate rating` scatter plot. |

---

## Predictive Modeling Results

Target: **`Aggregate rating`**  
Features (`8`): `Average Cost for two`, `Price range`, `Votes`, `Has Table booking_Encoded`, `Has Online delivery_Encoded`, `Restaurant Name Length`, `Address Length`, `Cuisine Count`  
Split: **80% train (`7,640`) / 20% test (`1,911`)**, `random_state=42` (`Rating color` and `Rating text` excluded to prevent target leakage).

| Model | MAE | RMSE | R² Score |
| :--- | ---: | ---: | ---: |
| Linear Regression | 1.0781 | 1.2919 | 0.2667 |
| Decision Tree Regressor | 0.3036 | 0.4704 | 0.9028 |
| **Random Forest Regressor** (`n_estimators=100`) | **0.2178** | **0.3348** | **0.9508** |

**Top Feature Drivers (Random Forest):** `Votes` is the strongest predictor, followed by `Average Cost for two`, `Address Length`, and `Restaurant Name Length`.

---

## Visualizations

Saved charts from the notebooks are stored in [`Visuals/`](Visuals/):

| Rating Distribution | Rating Categories |
| :---: | :---: |
| ![Aggregate Rating Distribution](Visuals/Aggregate%20Rating%20Distribution.png) | ![Count by Rating Category](Visuals/Count%20by%20Rating%20Category.png) |

| Top 10 Cities by Restaurant Count | Top 10 Cuisines by Frequency |
| :---: | :---: |
| ![Top 10 Cities by Number of Restaurants](Visuals/Cities%20by%20Number%20of%20Restaurants.png) | ![Top 10 Cuisines](Visuals/Top%20Cuisines.png) |

| Average Rating by Price Range | Top 10 Highest-Rated Cuisines (Min. 50 Restaurants) |
| :---: | :---: |
| ![Average Aggregate Rating by Price Range](Visuals/Average%20Aggregate%20Rating%20by%20Price.png) | ![Top 10 Highest-Rated Cuisines](Visuals/High%20Rated%20Cuisines.png) |

**Average Rating Across Top 10 Cities & Top 10 Cuisines**
![Average Rating by Cities and Cuisines](Visuals/Ratings%20by%20Cities%20%26%20Cuisines.png)

**Aggregate Rating vs. Price Range, Online Delivery & Votes**
![Aggregate Rating Relationships](Visuals/Aggregate%20Rating.png)

---

## Tech Stack

- **Language:** Python 3
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Folium
- **Machine Learning:** Scikit-Learn (`train_test_split`, `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, evaluation metrics)
- **Environment:** Jupyter Notebook

---

## Getting Started

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Cognifyz_Data_Science_Internship-Dushyant_Pratap_Singh_Parmar
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn folium jupyter
   ```

3. **Update the dataset path in the notebooks**  
   Each notebook currently loads the CSV via a hardcoded local Windows path:
   ```python
   df = pd.read_csv(r"C:\Users\91982\Documents\COGNIFYZ\Dataset.csv")
   ```
   Replace it with the relative repository path before re-running:
   ```python
   df = pd.read_csv("../Dataset/Dataset.csv")
   ```

4. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook
   ```
   Open and run notebooks in order from `Level_1/` → `Level_2/` → `Level_3/`.

---

## Future Improvements

- Replace hardcoded paths and bundle preprocessing/feature engineering into a reusable Python module or `scikit-learn` `Pipeline`.
- Add hyperparameter tuning and cross-validation (e.g., `GridSearchCV` / k-fold CV) and evaluate on rated restaurants separately from unrated (`0.0`) listings.
- Incorporate geospatial clustering or city-level target encoding, review sentiment analysis (NLP), and time-series demand data if available.
- Remove `.ipynb_checkpoints/` and add a `requirements.txt` and `.gitignore` for cleaner reproducibility.
