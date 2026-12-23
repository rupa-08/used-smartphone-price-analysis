# Used Smartphone Price Analytics

## Project Overview

This project was completed as part of my CSDA 6010 Analytics Practicum course in the Master's in Data Analytics program at Webster University. The main purpose of this project is to understand how historical smartphone data and machine learning can help used smartphone sellers make better pricing, inventory, and product-related decisions.

Through this project, I wanted to learn how smartphone characteristics such as brand, original price, usage duration, and technical specifications are associated with used smartphone prices. I also wanted to understand which machine learning models provide better predictive performance for different business problems.

## Dataset

This project uses the used_device_data.csv dataset, which contains information about smartphone characteristics, technical specifications, usage duration, and normalized new and used prices.

- Total observations: 3,454
- Original variables: 15
- Observations after data cleaning: 3,253
- Duplicate observations: 0

The dataset includes information such as:

- Device brand and operating system
- Screen size and network connectivity
- Front and rear camera specifications
- Internal memory and RAM
- Battery capacity and weight
- Release year and days used
- Normalized new and used smartphone prices

## Business and Analytical Problems

1. Predicting used smartphone prices based on available smartphone characteristics.
2. Classifying smartphones into high and low value retention categories.
3. Classifying smartphones into high and low price categories.

These analytical problems are developed to support pricing decisions, inventory selection, product categorization, and customer targeting.

## Methodology

- Data cleaning and preprocessing
- Missing, duplicate, and zero value analysis
- Exploratory data analysis and visualization
- Descriptive statistics and correlation analysis
- Predictor analysis and multicollinearity analysis
- Feature engineering and data transformation
- Data partitioning (70% training, 15% validation, and 15% testing)
- Regression and classification model development
- Model comparison and performance evaluation
- Variable importance and prediction error analysis

## Machine Learning Models

### Regression

- Multiple Linear Regression
- Polynomial Regression
- Decision Tree Regression
- Random Forest Regression

### Classification

- Logistic Regression
- Decision Tree
- Naive Bayes
- Random Forest
- Gradient Boosting

## Key Findings

- Normalized new price was the most important predictor of used smartphone price, with a correlation of 0.8318.
- Technical specifications such as screen size, battery capacity, internal memory, and camera specifications also provided useful information for price prediction.
- Smartphones used for longer periods generally had lower resale prices.
- Apple and Google smartphones had relatively higher median normalized used prices compared to other brands in the dataset.
- Random Forest was selected for used smartphone price prediction, with a test RMSE of 0.2292, MAE of 0.1808, and MAPE of 4.20%.
- Random Forest performed best for value retention classification, with a test accuracy of 82.99% and AUC of 0.8977.
- Gradient Boosting performed best for price category classification, with a test accuracy of 88.11% and AUC of 0.9551.

All price predictions and regression errors are measured on the normalized price scale rather than actual dollar prices.

## Tools and Technologies

- **Programming Language:** R
- **Libraries:** dplyr, ggplot2, corrplot, car, caret, pROC, rpart, rpart.plot, randomForest, forecast, e1071, and gbm
- **Techniques:** Data Analysis, Data Visualization, Regression, and Classification

## How to Run

1. Download or clone this repository.
2. Keep used_device_data.csv in the R script's working directory.
3. Install the required R libraries.
4. Run the R script.
5. Generated charts and model evaluation results will be saved in the output_project_1 folder.

## Conclusion

From this project, I learned how data preprocessing, exploratory data analysis, feature engineering, and machine learning can be used together to solve different business problems.

The results show that Random Forest and Gradient Boosting provide useful predictive performance for used smartphone pricing, value retention, and price classification.

However, other information such as actual smartphone condition, battery health, and current market prices should also be considered before making final pricing and inventory decisions.

## Author
Rupa Shrestha