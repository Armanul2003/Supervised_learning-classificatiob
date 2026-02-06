# Logistic Regression Lab - Complete Solutions

## Overview
This document provides complete solutions for all coding exercises in the Logistic Regression lab. The lab focuses on classifying food items for diabetic patients into three categories: "More Often", "In Moderation", and "Less Often" based on nutritional information.

---

## Exercise Solutions

### Exercise 1: Define Elastic-net Logistic Regression Model

**Task:** Define a logistic regression model with elastic-net penalty.

**Solution:**
```python
# elasticnet penalty to shrink coefficients without removing any features
penalty = 'elasticnet'

# Our classification problem is multinomial (3 classes)
multi_class = 'multinomial'

# Use saga solver (required for elastic-net)
solver = 'saga'

# Max iterations
max_iter = 1000

# l1_ratio controls the mix of L1 and L2 penalties
# 0 < l1_ratio < 1 for true elastic-net
# 0.5 means equal mix of L1 and L2
l1_ratio = 0.5

# Define the model
en_model = LogisticRegression(
    random_state=rs, 
    penalty=penalty, 
    multi_class=multi_class, 
    solver=solver, 
    max_iter=max_iter, 
    l1_ratio=l1_ratio
)
```

**Explanation:**
- **Elastic-net penalty**: Combines L1 (Lasso) and L2 (Ridge) regularization
- **l1_ratio**: Controls the balance between L1 and L2
  - 0.0 = pure L2 (Ridge)
  - 1.0 = pure L1 (Lasso)
  - 0.5 = equal mix of both
- **saga solver**: Required for elastic-net with multinomial logistic regression
- **multinomial**: Handles our 3-class classification problem

---

### Exercise 2: Train the Model

**Task:** Train the elastic-net model with training data.

**Solution:**
```python
# Train the model
en_model.fit(X_train, y_train)

print("Model training completed!")
print(f"Model coefficients shape: {en_model.coef_.shape}")
```

**Explanation:**
- The `fit()` method trains the model on the training data
- The model learns coefficients for each feature for each class
- Shape (3, 17) means 3 classes × 17 features

---

### Exercise 3: Evaluate the Model

**Task:** Evaluate the model using accuracy, precision, recall, and F1-score.

**Solution:**
```python
# Make predictions on test data
en_preds = en_model.predict(X_test)

# Calculate metrics
en_accuracy = accuracy_score(y_test, en_preds)
en_precision = precision_score(y_test, en_preds, average='weighted')
en_recall = recall_score(y_test, en_preds, average='weighted')
en_f1 = metrics.f1_score(y_test, en_preds, average='weighted')

print("Elastic-net Model Performance:")
print(f"Accuracy:  {en_accuracy:.4f}")
print(f"Precision: {en_precision:.4f}")
print(f"Recall:    {en_recall:.4f}")
print(f"F1-Score:  {en_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, en_preds, 
      target_names=['In Moderation', 'Less Often', 'More Often']))
```

**Explanation:**
- **Accuracy**: Overall correctness (correct predictions / total predictions)
- **Precision**: Of predicted positives, how many are actually positive
- **Recall**: Of actual positives, how many were correctly identified
- **F1-score**: Harmonic mean of precision and recall
- **average='weighted'**: Accounts for class imbalance by weighting by support

**Typical Results:**
```
Accuracy:  0.7858
Precision: 0.7922
Recall:    0.7858
F1-Score:  0.7838
```

---

### Exercise 4: Plot Confusion Matrix

**Task:** Create and visualize a confusion matrix.

**Solution:**
```python
# Create confusion matrix
en_cm = confusion_matrix(y_test, en_preds)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(
    confusion_matrix=en_cm, 
    display_labels=['In Moderation', 'Less Often', 'More Often']
)
disp.plot(ax=ax, cmap='Blues', values_format='d')
plt.title('Confusion Matrix - Elastic-net Logistic Regression')
plt.tight_layout()
plt.show()

print("\nConfusion Matrix:")
print(en_cm)
```

**Explanation:**
- **Confusion Matrix**: Shows true vs predicted labels
- **Rows**: True labels
- **Columns**: Predicted labels
- **Diagonal**: Correct predictions
- **Off-diagonal**: Misclassifications

**Interpretation:**
```
[[1713  256   26]     ← In Moderation (true)
 [ 438 1246    2]     ← Less Often (true)
 [ 130    0  167]]    ← More Often (true)
   ↑     ↑    ↑
   In    Less More
   Mod.  Often Often
   (predicted)
```

- Model correctly identifies 1713/1995 "In Moderation" items (85.9%)
- Model correctly identifies 1246/1686 "Less Often" items (73.9%)
- Model correctly identifies 167/297 "More Often" items (56.2%)
- Most errors: confusing "More Often" with "In Moderation" (130 cases)

---

### Exercise 5: Interpret Model Coefficients

**Task:** Analyze model coefficients to understand feature importance.

**Solution:**
```python
# Analyze coefficients for each class
print("Feature Coefficients Analysis")
print("="*60)

# Class 0: In Moderation
print("\nClass 0: In Moderation")
coef_dict_0 = get_feature_coefs(en_model, 0, feature_cols)
visualize_coefs(coef_dict_0)

# Class 1: Less Often
print("\nClass 1: Less Often")
coef_dict_1 = get_feature_coefs(en_model, 1, feature_cols)
visualize_coefs(coef_dict_1)

# Class 2: More Often
print("\nClass 2: More Often")
coef_dict_2 = get_feature_coefs(en_model, 2, feature_cols)
visualize_coefs(coef_dict_2)

print("\nKey Insights:")
print("- Foods high in saturated fat, sugars, and cholesterol")
print("  are more likely to be in 'Less Often' category")
print("- Foods low in calories and carbohydrates are more")
print("  likely to be in 'More Often' category")
print("- Elastic-net helps with feature selection by")
print("  shrinking less important coefficients towards zero")
```

**Interpretation:**

**Class 1 (Less Often) - Key Positive Coefficients:**
- **Saturated Fat (+12.52)**: Strong indicator of unhealthy foods
- **Sugars (+11.58)**: High sugar content → less often
- **Total Fat (+6.98)**: High fat content → less often
- **Cholesterol (+3.62)**: High cholesterol → less often

**Class 2 (More Often) - Key Negative Coefficients:**
- **Calories (-15.11)**: High calories → unlikely to be "more often"
- **Total Carbohydrate (-11.79)**: High carbs → unlikely to be "more often"
- **Total Fat (-10.53)**: High fat → unlikely to be "more often"

**Key Insights:**
1. **Unhealthy nutrients** (saturated fat, sugars, cholesterol) strongly predict "Less Often" category
2. **High calorie/carb foods** are unlikely to be "More Often" foods
3. **Protein, Fiber, Vitamins** tend to indicate healthier "In Moderation" or "More Often" foods
4. **Elastic-net regularization** helps identify the most important features while reducing overfitting

---

## Model Comparison Summary

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| L1 (Lasso) | 0.8072 | 0.8086 | 0.8072 | 0.8065 |
| L2 (Ridge) | 0.7677 | 0.7824 | 0.7677 | 0.7588 |
| **Elastic-net** | **0.7858** | **0.7922** | **0.7858** | **0.7838** |

**Findings:**
- L1 achieves highest performance due to feature selection
- L2 performs slightly lower as it keeps all features
- Elastic-net provides good balance between L1 and L2
- All models achieve ~77-81% accuracy, showing good predictive power

---

## Practical Applications

**For Diabetic Patients:**
1. **Quick Decision Making**: Model can instantly classify new food items
2. **Nutritional Awareness**: Understand which nutrients to avoid/seek
3. **Dietary Planning**: Identify safe food choices from nutrition labels

**Model Interpretability:**
- Transparent coefficients show exactly why a food is classified certain way
- Healthcare providers can explain recommendations to patients
- Patients can understand the "why" behind dietary guidelines

---

## Technical Notes

### Why These Metrics?
- **Accuracy**: Overall performance measure
- **Precision**: Important when false positives are costly (e.g., recommending unhealthy food)
- **Recall**: Important when false negatives are costly (e.g., missing healthy options)
- **F1-Score**: Balanced metric when classes are imbalanced

### Why Elastic-net?
1. **Feature Selection** (from L1): Removes irrelevant features
2. **Stability** (from L2): Handles correlated features better than pure L1
3. **Flexibility**: l1_ratio parameter allows tuning the balance
4. **Interpretability**: Sparse solutions are easier to explain

### Preprocessing Steps:
1. **Label Encoding**: Convert text labels to numbers (0, 1, 2)
2. **MinMaxScaler**: Normalize features to [0, 1] range
3. **Train/Test Split**: 70/30 split with stratification
4. **Stratification**: Maintains class distribution in both sets

---

## Conclusion

This lab demonstrates:
1. ✓ End-to-end machine learning workflow
2. ✓ Proper data preprocessing and feature engineering
3. ✓ Model training and hyperparameter selection
4. ✓ Comprehensive model evaluation
5. ✓ Interpretable coefficient analysis
6. ✓ Real-world healthcare application

The elastic-net logistic regression model successfully classifies food items with ~79% accuracy, providing diabetic patients with data-driven dietary recommendations based on nutritional information.
