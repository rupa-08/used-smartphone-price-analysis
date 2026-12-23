# install.packages(c("dplyr", "ggplot2", "corrplot", "car", "caret", "pROC",
#                    "rpart", "rpart.plot", "randomForest", "forecast", "e1071", "gbm"))

library(ggplot2)
library(corrplot)
library(car)
library(caret)
library(pROC)
library(rpart)
library(rpart.plot)
library(randomForest)
library(forecast)
library(e1071)
library(gbm)
library(dplyr)

#------------------------------- OUTPUT FOLDER -------------------------------
# Keep all tables and charts for the report in one folder.
if (!dir.exists("output_project_1")) {
  dir.create("output_project_1")
}

#------------------------------- DATA IMPORT AND OVERVIEW -------------------------------
phone_data <- read.csv("used_device_data.csv",
                       stringsAsFactors = FALSE)
print(head(phone_data))
str(phone_data)
print(dim(phone_data))

#------------------------------- DATA CLEANING -------------------------------
#------------------------------- MISSING VALUE CHECK -------------------------------
colSums(is.na(phone_data)) # Check missing values
colMeans(is.na(phone_data)) * 100 # Missing value percentage

# Check rows with missing values.
missing_data <- phone_data[
  !complete.cases(phone_data),
]

print(missing_data)
# Remove rows with missing values as the amount of missing data is small.
phone_data <- na.omit(phone_data)

#------------------------------- DUPLICATE VALUE CHECK -------------------------------
sum(duplicated(phone_data))
#removing duplicate rows
phone_data <- phone_data[!duplicated(phone_data), ]

#------------------------------- ZERO VALUE CHECK -------------------------------
numeric_data <- phone_data[sapply(phone_data, is.numeric)]
zero_summary <- colSums(numeric_data == 0, na.rm = TRUE)
print(zero_summary)
# The result shows 30 zero values for the front camera.
# Check phones with zero front camera values.
zero_front_camera <- phone_data[
  phone_data$front_camera_mp == 0,
]
print(zero_front_camera)
# All 30 phones are Nokia devices with low specifications.
# Zero may mean the phone has no front camera, so we keep these values.

# Summary of categorical variables
table(phone_data$device_brand)
table(phone_data$os)
table(phone_data$X4g)
table(phone_data$X5g)

#------------------------------- EXPLORATORY DATA ANALYSIS (EDA) -------------------------------
#------------------------------- USED PRICE DISTRIBUTION -------------------------------
print(
  ggplot(phone_data, aes(x = normalized_used_price)) +
    geom_histogram(bins = 30, fill = "steelblue", color = "white") +
    labs(title = "Distribution of Used Phone Price",
         x = "Normalized Used Price",
         y = "Number of Phones")
)

#------------------------------- DAYS USED VS PRICE -------------------------------
print(
  ggplot(phone_data,
         aes(x = days_used, y = normalized_used_price)) +
    geom_point() +
    labs(title = "Days Used vs Used Phone Price",
         x = "Days Used",
         y = "Normalized Used Price")
)

#------------------------------- USED PRICE BY BRAND -------------------------------
print(
  ggplot(phone_data,
         aes(x = device_brand, y = normalized_used_price)) +
    geom_boxplot() +
    coord_flip() +
    labs(title = "Used Smartphone Price by Brand",
         x = "Device Brand",
         y = "Normalized Used Price")
)

#------------------------------- NEW PRICE VS USED PRICE -------------------------------
print(
  ggplot(phone_data,
         aes(x = normalized_new_price, y = normalized_used_price)) +
    geom_point() +
    geom_smooth(method = "lm", se = FALSE) +
    labs(title = "New Price vs Used Smartphone Price",
         x = "Normalized New Price",
         y = "Normalized Used Price")
)

#------------------------------- NUMERIC VARIABLE SUMMARY -------------------------------
# Summary of numerical variables
# AI assistance for the numerical summary function.
numeric_summary <- t(sapply(numeric_data, summary))
print(numeric_summary)

#------------------------------- CORRELATION ANALYSIS -------------------------------
correlation_matrix <- cor(numeric_data, use = "pairwise.complete.obs")
corrplot(correlation_matrix)
print(round(correlation_matrix, 4))

# Check VIF in Business Problem 1 using the regression model.

#------------------------------- DATA ENGINEERING/TRANSFORMATION -------------------------------
# Convert categorical variables into factors.
phone_data$device_brand <- as.factor(phone_data$device_brand)
phone_data$os <- as.factor(phone_data$os)
phone_data$X4g <- as.factor(phone_data$X4g)
phone_data$X5g <- as.factor(phone_data$X5g)

#------------------------------- TRAIN, VALIDATION AND TEST SPLIT -------------------------------
set.seed(123)

train_rows <- sample(
  1:nrow(phone_data),
  size = 0.70 * nrow(phone_data)
)

remaining_rows <- setdiff(
  1:nrow(phone_data),
  train_rows
)

validation_rows <- sample(
  remaining_rows,
  size = 0.50 * length(remaining_rows)
)

train_data <- phone_data[train_rows, ]
validation_data <- phone_data[validation_rows, ]

test_data <- phone_data[
  setdiff(remaining_rows, validation_rows),
]

#------------------------------- REGRESSION PERFORMANCE FUNCTION -------------------------------
# Calculate regression errors using actual and predicted prices.
regression_metrics <- function(actual, predicted) {
  result <- forecast::accuracy(predicted, actual)
  return(data.frame(
    RMSE = as.numeric(result[1, "RMSE"]),
    MAE = as.numeric(result[1, "MAE"]),
    MAPE = as.numeric(result[1, "MAPE"])))
}

#------------------------------- CLASSIFICATION METRICS -------------------------------
# Use High as the positive class and the same probability cutoff for all models.
classification_metrics <- function(actual, probability, threshold = 0.50) {
  actual <- factor(actual, levels = c("Low", "High"))
  predicted <- factor(ifelse(probability >= threshold, "High", "Low"),
                      levels = c("Low", "High"))
  
  confusion <- caret::confusionMatrix(predicted, actual, positive = "High")
  roc_result <- pROC::roc(actual, probability,
                          levels = c("Low", "High"),
                          direction = "<", quiet = TRUE)
  
  results <- data.frame(
    Accuracy = as.numeric(confusion$overall["Accuracy"]),
    Sensitivity = as.numeric(confusion$byClass["Sensitivity"]),
    Specificity = as.numeric(confusion$byClass["Specificity"]),
    Precision = as.numeric(confusion$byClass["Pos Pred Value"]),
    F1 = as.numeric(confusion$byClass["F1"]),
    Balanced_Accuracy = as.numeric(confusion$byClass["Balanced Accuracy"]),
    AUC = as.numeric(pROC::auc(roc_result))
  )
  return(results)
}

# Common probability cutoff for classification model comparison.
comparison_threshold <- 0.50


#------------------------------- BUSINESS PROBLEM 1 - USED SMARTPHONE PRICE PREDICTION -------------------------------
# Business Problem 1: Sellers need a consistent reference price for used phones.
# Analytical Problem 1: Compare four regression models to predict normalized used price.

# Select predictors for used price prediction.
bp1_formula <- normalized_used_price ~
  device_brand +
  os +
  screen_size +
  X4g +
  X5g +
  rear_camera_mp +
  front_camera_mp +
  internal_memory +
  ram +
  battery +
  weight +
  release_year +
  days_used +
  normalized_new_price

#------------------------------- MULTIPLE LINEAR REGRESSION -------------------------------
# Model 1: Multiple Linear Regression
regression_model <- lm(bp1_formula, data = train_data)
summary(regression_model)
linear_validation <- predict(regression_model, newdata = validation_data)

#------------------------------- MULTICOLLINEARITY ANALYSIS -------------------------------
# Check multicollinearity between predictor variables.
vif_results <- vif(regression_model)
print(vif_results)

write.csv(
  vif_results,
  "output_project_1/multicollinearity_results.csv"
)

#------------------------------- POLYNOMIAL REGRESSION -------------------------------
# Model 2: Polynomial Regression
# Exclude release year from the polynomial model.
# Use degree two to capture nonlinear price relationships.
poly_model <- lm(
  normalized_used_price ~
    poly(screen_size, 2, raw = TRUE) +
    poly(rear_camera_mp, 2, raw = TRUE) +
    poly(front_camera_mp, 2, raw = TRUE) +
    poly(internal_memory, 2, raw = TRUE) +
    poly(ram, 2, raw = TRUE) +
    poly(battery, 2, raw = TRUE) +
    poly(weight, 2, raw = TRUE) +
    poly(days_used, 2, raw = TRUE) +
    normalized_new_price +
    device_brand +
    os +
    X4g +
    X5g,
  data = train_data
)

summary(poly_model)
polynomial_validation <- predict(poly_model, newdata = validation_data)

#------------------------------- DECISION TREE REGRESSION -------------------------------
# Model 3: Decision Tree Regression
tree_model <- rpart(bp1_formula, data = train_data, method = "anova")
print(tree_model)
rpart.plot(tree_model, main = "Decision Tree Regression")
tree_validation <- predict(tree_model, newdata = validation_data)

#------------------------------- RANDOM FOREST REGRESSION -------------------------------
# Model 4: Random Forest Regression
# Keep the same random seed sequence for consistent results.
random_forest_model <- randomForest(bp1_formula, data = train_data,
                                    ntree = 500, importance = TRUE)
print(random_forest_model)
rf_validation <- predict(random_forest_model, newdata = validation_data)

# Save the regression tree diagram.
png("output_project_1/regression_decision_tree.png", width = 1600, height = 1000, res = 150)
rpart.plot(tree_model, main = "Decision Tree Regression")
dev.off()

#------------------------------- REGRESSION MODEL COMPARISON -------------------------------
validation_comparison <- bind_rows(
  data.frame(Model = "Multiple Linear Regression",
             regression_metrics(validation_data$normalized_used_price, linear_validation)),
  data.frame(Model = "Polynomial Regression",
             regression_metrics(validation_data$normalized_used_price, polynomial_validation)),
  data.frame(Model = "Decision Tree",
             regression_metrics(validation_data$normalized_used_price, tree_validation)),
  data.frame(Model = "Random Forest",
             regression_metrics(validation_data$normalized_used_price, rf_validation)))

validation_comparison <- validation_comparison %>% arrange(RMSE)
print("Regression Model Validation Performance:")
print(validation_comparison)

# Save regression validation results.
write.csv(
  validation_comparison,
  "output_project_1/regression_validation_performance.csv",
  row.names = FALSE
)

#------------------------------- SELECTING BEST REGRESSION MODEL -------------------------------
# Select the model with lowest validation RMSE.
best_model <- validation_comparison$Model[1]
print("Best Regression Model:")
print(best_model)

#------------------------------- FINAL REGRESSION TEST EVALUATION -------------------------------
# Use only the selected model for test prediction.
final_prediction <- switch(best_model,
                           "Multiple Linear Regression" = predict(regression_model, newdata = test_data),
                           "Polynomial Regression" = predict(poly_model, newdata = test_data),
                           "Decision Tree" = predict(tree_model, newdata = test_data),
                           "Random Forest" = predict(random_forest_model, newdata = test_data))

final_accuracy <- forecast::accuracy(final_prediction, test_data$normalized_used_price)
print(final_accuracy)

final_results <- data.frame(Model = best_model,
                            Test_RMSE = as.numeric(final_accuracy[1, "RMSE"]),
                            Test_MAE = as.numeric(final_accuracy[1, "MAE"]),
                            Test_MAPE = as.numeric(final_accuracy[1, "MAPE"]))
print("Final Regression Test Performance:")
print(final_results)

# Save final regression test results.
write.csv(
  final_results,
  "output_project_1/final_regression_test_performance.csv",
  row.names = FALSE
)

#------------------------------- ACTUAL VS. PREDICTED -------------------------------
# This plot helps evaluate how close predictions are to the actual used phone prices.
comparison_data <- data.frame(
  Actual = test_data$normalized_used_price,
  Predicted = final_prediction
)

# Compare actual and predicted prices.
regression_plot <- ggplot(
  comparison_data,
  aes(x = Actual, y = Predicted)
) +
  geom_point(
    color = "darkgreen",
    alpha = 0.5
  ) +
  geom_abline(
    slope = 1,
    intercept = 0,
    color = "red"
  ) +
  labs(
    title = paste(best_model, ": Actual vs Predicted Price"),
    x = "Actual Used Price",
    y = "Predicted Used Price"
  )

print(regression_plot)
ggsave("output_project_1/regression_actual_vs_predicted.png", regression_plot, width = 7, height = 5, dpi = 300)

#------------------------------- RANDOM FOREST VARIABLE IMPORTANCE -------------------------------
if (best_model == "Random Forest") {
  
  varImpPlot(
    random_forest_model,
    main = "Random Forest Variable Importance"
  )
  
  png("output_project_1/random_forest_variable_importance.png", width = 1800, height = 1200, res = 150)
  varImpPlot(random_forest_model, main = "Random Forest Variable Importance")
  dev.off()
  importance_table <- data.frame(Predictor = rownames(importance(random_forest_model)),
                                 importance(random_forest_model), row.names = NULL)
  print(importance_table)
  write.csv(importance_table, "output_project_1/random_forest_variable_importance.csv", row.names = FALSE)
  
}


#------------------------------- BUSINESS PROBLEM 2 - VALUE RETENTION CLASSIFICATION -------------------------------
# Business Problem 2: Sellers need to identify phones that retain value better.
# Analytical Problem 2: Compare five classification models to predict high or low value retention.
# Use the existing training, validation and test datasets.

#------------------------------- VALUE RETENTION TARGET -------------------------------
# Price gap is the difference between normalized new and used price.
# A smaller gap indicates better value retention on a comparable normalized scale, not actual dollar loss.
train_gap <- train_data$normalized_new_price - train_data$normalized_used_price
validation_gap <- validation_data$normalized_new_price - validation_data$normalized_used_price
test_gap <- test_data$normalized_new_price - test_data$normalized_used_price
# I use training median as cutoff to avoid data leak
retention_gap_cutoff <- median(train_gap)

# Gap at or below cutoff means High retention; above cutoff means Low retention.
train_data$retention_category <- factor(ifelse(train_gap <= retention_gap_cutoff, "High", "Low"), levels = c("Low", "High"))
validation_data$retention_category <- factor(ifelse(validation_gap <= retention_gap_cutoff, "High", "Low"), levels = c("Low", "High"))
test_data$retention_category <- factor(ifelse(test_gap <= retention_gap_cutoff, "High", "Low"), levels = c("Low", "High"))

# Check cutoff and class distribution.
print(retention_gap_cutoff)
print(rbind(Training = table(train_data$retention_category),
            Validation = table(validation_data$retention_category),
            Test = table(test_data$retention_category)))

# Convert the target to 1 for High and 0 for Low for Gradient Boosting.
train_data$retention_category_num <- ifelse(train_data$retention_category == "High", 1, 0)

# Exclude actual used price, price gap and other targets to avoid data leakage.
# New price is available before prediction but also forms part of the price gap.
bp2_formula <- retention_category ~
  device_brand +
  os +
  screen_size +
  X4g +
  X5g +
  rear_camera_mp +
  front_camera_mp +
  internal_memory +
  ram +
  battery +
  weight +
  release_year +
  days_used +
  normalized_new_price

# Formula for Gradient Boosting.
bp2_gbm_formula <- retention_category_num ~
  device_brand +
  os +
  screen_size +
  X4g +
  X5g +
  rear_camera_mp +
  front_camera_mp +
  internal_memory +
  ram +
  battery +
  weight +
  release_year +
  days_used +
  normalized_new_price

#------------------------------- LOGISTIC REGRESSION -------------------------------
# Model 1: Logistic Regression
retention_logistic <- glm(bp2_formula,
                          data = train_data, family = binomial())
retention_prob_logistic <- predict(retention_logistic,
                                   newdata = validation_data, type = "response")

#------------------------------- DECISION TREE -------------------------------
# Model 2: Decision Tree
set.seed(123)
retention_tree <- rpart(bp2_formula,
                        data = train_data, method = "class")
retention_prob_tree <- predict(retention_tree,
                               newdata = validation_data, type = "prob")[, "High"]

#------------------------------- NAIVE BAYES -------------------------------
# Model 3: Naive Bayes
retention_naive_bayes <- e1071::naiveBayes(bp2_formula,
                                           data = train_data, laplace = 1)
retention_prob_naive_bayes <- predict(retention_naive_bayes,
                                      newdata = validation_data, type = "raw")[, "High"]

#------------------------------- RANDOM FOREST -------------------------------
# Model 4: Random Forest
set.seed(123)
retention_rf <- randomForest(bp2_formula,
                             data = train_data, ntree = 500)
retention_prob_rf <- predict(retention_rf,
                             newdata = validation_data, type = "prob")[, "High"]

#------------------------------- GRADIENT BOOSTING -------------------------------
# Model 5: Gradient Boosting
set.seed(123)
retention_gbm <- gbm::gbm(bp2_gbm_formula,
                          data = train_data,
                          distribution = "bernoulli",
                          n.trees = 200,
                          interaction.depth = 2,
                          shrinkage = 0.05,
                          n.minobsinnode = 20,
                          verbose = FALSE)
retention_prob_gbm <- predict(retention_gbm,
                              newdata = validation_data,
                              n.trees = 200, type = "response")

#------------------------------- VALIDATION MODEL COMPARISON -------------------------------
# Compare models using the same metrics and probability cutoff of 0.50.
# High retention is the positive class for these models.
retention_results <- bind_rows(
  data.frame(Model = "Logistic Regression",
             classification_metrics(validation_data$retention_category, retention_prob_logistic, comparison_threshold)),
  data.frame(Model = "Decision Tree",
             classification_metrics(validation_data$retention_category, retention_prob_tree, comparison_threshold)),
  data.frame(Model = "Naive Bayes",
             classification_metrics(validation_data$retention_category, retention_prob_naive_bayes, comparison_threshold)),
  data.frame(Model = "Random Forest",
             classification_metrics(validation_data$retention_category, retention_prob_rf, comparison_threshold)),
  data.frame(Model = "Gradient Boosting",
             classification_metrics(validation_data$retention_category, retention_prob_gbm, comparison_threshold))
)

retention_results <- retention_results %>%
  arrange(desc(Accuracy), desc(AUC))
print("Value Retention Validation Model Comparison:")
print(retention_results, digits = 4, row.names = FALSE)

# Save retention validation results.
write.csv(
  retention_results,
  "output_project_1/retention_validation_performance.csv",
  row.names = FALSE
)

#------------------------------- SELECTING BEST RETENTION MODEL -------------------------------
# Select the highest validation accuracy and use AUC if accuracy is equal.
best_retention_model <- retention_results$Model[1]
print(paste("Best Value Retention Model:", best_retention_model))

retention_best_validation_prob <- switch(best_retention_model,
                                         "Logistic Regression" = retention_prob_logistic,
                                         "Decision Tree" = retention_prob_tree,
                                         "Naive Bayes" = retention_prob_naive_bayes,
                                         "Random Forest" = retention_prob_rf,
                                         "Gradient Boosting" = retention_prob_gbm)

retention_validation_prediction <- factor(
  ifelse(retention_best_validation_prob >= comparison_threshold, "High", "Low"),
  levels = c("Low", "High"))
retention_validation_matrix <- table(Actual = validation_data$retention_category,
                                     Predicted = retention_validation_prediction)
print("Value Retention Validation Confusion Matrix:")
print(retention_validation_matrix)

retention_validation_confusion_table <- data.frame(
  Actual = rownames(retention_validation_matrix),
  Predicted_Low = as.numeric(retention_validation_matrix[, "Low"]),
  Predicted_High = as.numeric(retention_validation_matrix[, "High"]))

# Save retention validation confusion matrix.
write.csv(
  retention_validation_confusion_table,
  "output_project_1/retention_validation_confusion_matrix.csv",
  row.names = FALSE
)

#------------------------------- FINAL TEST EVALUATION -------------------------------
# Predict test data only with the selected retention model.
retention_test_probability <- switch(best_retention_model,
                                     "Logistic Regression" = predict(retention_logistic, newdata = test_data, type = "response"),
                                     "Decision Tree" = predict(retention_tree, newdata = test_data, type = "prob")[, "High"],
                                     "Naive Bayes" = predict(retention_naive_bayes, newdata = test_data, type = "raw")[, "High"],
                                     "Random Forest" = predict(retention_rf, newdata = test_data, type = "prob")[, "High"],
                                     "Gradient Boosting" = predict(retention_gbm, newdata = test_data, n.trees = 200, type = "response"))

retention_test_prediction <- factor(
  ifelse(retention_test_probability >= comparison_threshold, "High", "Low"),
  levels = c("Low", "High"))
retention_test_matrix <- table(Actual = test_data$retention_category,
                               Predicted = retention_test_prediction)
print("Value Retention Final Test Confusion Matrix:")
print(retention_test_matrix)

retention_test_confusion_table <- data.frame(
  Actual = rownames(retention_test_matrix),
  Predicted_Low = as.numeric(retention_test_matrix[, "Low"]),
  Predicted_High = as.numeric(retention_test_matrix[, "High"]))

# Save retention test confusion matrix.
write.csv(
  retention_test_confusion_table,
  "output_project_1/retention_test_confusion_matrix.csv",
  row.names = FALSE
)

retention_final_test <- data.frame(
  Model = best_retention_model,
  classification_metrics(test_data$retention_category,
                         retention_test_probability, comparison_threshold))
print("Final Value Retention Test Performance:")
print(retention_final_test, digits = 4, row.names = FALSE)

# Save retention test results.
write.csv(
  retention_final_test,
  "output_project_1/retention_final_test_performance.csv",
  row.names = FALSE
)

#------------------------------- ROC CURVE FOR SELECTED RETENTION MODEL -------------------------------
retention_roc <- pROC::roc(test_data$retention_category, retention_test_probability,
                           levels = c("Low", "High"), direction = "<", quiet = TRUE)
plot(retention_roc, main = paste("Value Retention Test ROC -", best_retention_model),
     print.auc = TRUE)
png("output_project_1/retention_final_roc.png", width = 1400, height = 1000, res = 150)
plot(retention_roc, main = paste("Value Retention Test ROC -", best_retention_model),
     print.auc = TRUE)
dev.off()



#------------------------------- BUSINESS PROBLEM 3 - USED PRICE CATEGORY CLASSIFICATION -------------------------------
# Business Problem 3: Sellers need to group phones into low and high price categories.
# Analytical Problem 3: Compare five classification models to predict price category.

#------------------------------- PRICE CATEGORY TARGET -------------------------------
# Use the training median as the cutoff to avoid data leakage.
median_price <- median(train_data$normalized_used_price)

# Price at or below the cutoff means Low; above the cutoff means High.
train_data$price_category <- factor(ifelse(train_data$normalized_used_price <= median_price, "Low", "High"), levels = c("Low", "High"))
validation_data$price_category <- factor(ifelse(validation_data$normalized_used_price <= median_price, "Low", "High"), levels = c("Low", "High"))
test_data$price_category <- factor(ifelse(test_data$normalized_used_price <= median_price, "Low", "High"), levels = c("Low", "High"))

# Target 1 for High and 0 for Low for Gradient Boosting.
train_data$price_category_num <- ifelse(train_data$price_category == "High", 1, 0)

# Exclude actual used price and other targets to avoid data leakage.
bp3_formula <- price_category ~
  device_brand +
  os +
  screen_size +
  X4g +
  X5g +
  rear_camera_mp +
  front_camera_mp +
  internal_memory +
  ram +
  battery +
  weight +
  release_year +
  days_used +
  normalized_new_price

# Formula for Gradient Boosting.
bp3_gbm_formula <- price_category_num ~
  device_brand +
  os +
  screen_size +
  X4g +
  X5g +
  rear_camera_mp +
  front_camera_mp +
  internal_memory +
  ram +
  battery +
  weight +
  release_year +
  days_used +
  normalized_new_price

#------------------------------- LOGISTIC REGRESSION -------------------------------
# Model 1: Logistic Regression
model_logistic <- glm(bp3_formula,
                      data = train_data,
                      family = binomial())
summary(model_logistic)
validation_prob_logistic <- predict(model_logistic,
                                    newdata = validation_data,
                                    type = "response")

#------------------------------- DECISION TREE CLASSIFICATION -------------------------------
# Model 2: Decision Tree Classification
set.seed(123)
classification_model <- rpart(bp3_formula,
                              data = train_data,
                              method = "class")
print(classification_model)
rpart.plot(classification_model, main = "Decision Tree Classification")
validation_prob_tree <- predict(classification_model,
                                newdata = validation_data,
                                type = "prob")[, "High"]

# Save classification tree.
png("output_project_1/classification_decision_tree.png", width = 1600, height = 1000, res = 150)
rpart.plot(classification_model, main = "Decision Tree Classification")
dev.off()

#------------------------------- NAIVE BAYES -------------------------------
# Model 3: Naive Bayes
model_naive_bayes <- e1071::naiveBayes(bp3_formula,
                                       data = train_data,
                                       laplace = 1)
validation_prob_naive_bayes <- predict(model_naive_bayes,
                                       newdata = validation_data,
                                       type = "raw")[, "High"]

#------------------------------- RANDOM FOREST CLASSIFICATION -------------------------------
# Model 4: Random Forest Classification
set.seed(123)
model_random_forest <- randomForest(bp3_formula,
                                    data = train_data,
                                    ntree = 500,
                                    importance = TRUE)
print(model_random_forest)
validation_prob_random_forest <- predict(model_random_forest,
                                         newdata = validation_data,
                                         type = "prob")[, "High"]

#------------------------------- GRADIENT BOOSTING -------------------------------
# Model 5: Gradient Boosting
set.seed(123)
model_gbm <- gbm::gbm(bp3_gbm_formula,
                      data = train_data,
                      distribution = "bernoulli",
                      n.trees = 200,
                      interaction.depth = 2,
                      shrinkage = 0.05,
                      n.minobsinnode = 20,
                      verbose = FALSE)
validation_prob_gbm <- predict(model_gbm,
                               newdata = validation_data,
                               n.trees = 200,
                               type = "response")

#------------------------------- VALIDATION MODEL COMPARISON -------------------------------
classification_results <- bind_rows(
  data.frame(Model = "Logistic Regression",
             classification_metrics(validation_data$price_category, validation_prob_logistic, comparison_threshold)),
  data.frame(Model = "Decision Tree",
             classification_metrics(validation_data$price_category, validation_prob_tree, comparison_threshold)),
  data.frame(Model = "Naive Bayes",
             classification_metrics(validation_data$price_category, validation_prob_naive_bayes, comparison_threshold)),
  data.frame(Model = "Random Forest",
             classification_metrics(validation_data$price_category, validation_prob_random_forest, comparison_threshold)),
  data.frame(Model = "Gradient Boosting",
             classification_metrics(validation_data$price_category, validation_prob_gbm, comparison_threshold))
)

# Select highest validation accuracy. Use AUC if accuracies are equal.
classification_results <- classification_results %>%
  arrange(desc(Accuracy), desc(AUC))
print("Validation Classification Model Comparison:")
print(classification_results, digits = 4, row.names = FALSE)

# Save price classification validation results.
write.csv(
  classification_results,
  "output_project_1/classification_validation_performance.csv",
  row.names = FALSE
)

#------------------------------- SELECTING BEST CLASSIFICATION MODEL -------------------------------
best_classification_model <- classification_results$Model[1]
print("Best Classification Model:")
print(best_classification_model)

best_validation_probability <- switch(best_classification_model,
                                      "Logistic Regression" = validation_prob_logistic,
                                      "Naive Bayes" = validation_prob_naive_bayes,
                                      "Decision Tree" = validation_prob_tree,
                                      "Random Forest" = validation_prob_random_forest,
                                      "Gradient Boosting" = validation_prob_gbm
)

validation_data_prediction <- factor(
  ifelse(best_validation_probability >= comparison_threshold, "High", "Low"),
  levels = c("Low", "High")
)
validation_data_table <- table(Actual = validation_data$price_category,
                               Predicted = validation_data_prediction)
print("Selected Model Validation Confusion Matrix:")
print(validation_data_table)

validation_confusion_table <- data.frame(
  Actual = rownames(validation_data_table),
  Predicted_Low = as.numeric(validation_data_table[, "Low"]),
  Predicted_High = as.numeric(validation_data_table[, "High"]))

# Save validation confusion matrix.
write.csv(
  validation_confusion_table,
  "output_project_1/validation_confusion_matrix.csv",
  row.names = FALSE
)

#------------------------------- FINAL TEST PREDICTION -------------------------------
# Evaluate only the model selected using validation data.
final_test_probability <- switch(best_classification_model,
                                 "Logistic Regression" = predict(model_logistic, newdata = test_data, type = "response"),
                                 "Naive Bayes" = predict(model_naive_bayes, newdata = test_data, type = "raw")[, "High"],
                                 "Decision Tree" = predict(classification_model, newdata = test_data, type = "prob")[, "High"],
                                 "Random Forest" = predict(model_random_forest, newdata = test_data, type = "prob")[, "High"],
                                 "Gradient Boosting" = predict(model_gbm, newdata = test_data, n.trees = 200, type = "response")
)

test_data_prediction <- factor(
  ifelse(final_test_probability >= comparison_threshold, "High", "Low"),
  levels = c("Low", "High")
)

test_data_table <- table(Actual = test_data$price_category,
                         Predicted = test_data_prediction)
print("Final Test Confusion Matrix:")
print(test_data_table)

test_confusion_table <- data.frame(
  Actual = rownames(test_data_table),
  Predicted_Low = as.numeric(test_data_table[, "Low"]),
  Predicted_High = as.numeric(test_data_table[, "High"]))

# Save final test confusion matrix.
write.csv(
  test_confusion_table,
  "output_project_1/final_test_confusion_matrix.csv",
  row.names = FALSE
)

final_classification_test <- data.frame(
  Model = best_classification_model,
  classification_metrics(test_data$price_category, final_test_probability, comparison_threshold)
)
print("Final Selected Classification Model Performance:")
print(final_classification_test, digits = 4, row.names = FALSE)

# Save final classification test results.
write.csv(
  final_classification_test,
  "output_project_1/final_classification_test_performance.csv",
  row.names = FALSE
)

#------------------------------- ROC CURVE FOR SELECTED MODEL -------------------------------
final_roc <- pROC::roc(test_data$price_category, final_test_probability,
                       levels = c("Low", "High"), direction = "<", quiet = TRUE)
plot(final_roc, main = paste("Test ROC Curve -", best_classification_model), print.auc = TRUE)

png("output_project_1/final_classification_roc.png", width = 1400, height = 1000, res = 150)
plot(final_roc, main = paste("Test ROC Curve -", best_classification_model), print.auc = TRUE)
dev.off()