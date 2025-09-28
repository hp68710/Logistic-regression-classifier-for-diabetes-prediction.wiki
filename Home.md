# Logistic Regression on Diabetes Dataset

This project implements **Logistic Regression** manually and compares it with scikit-learn’s implementation, using the **Pima Indians Diabetes dataset**.

## 🔹 What is Logistic Regression?

Logistic Regression is a **classification algorithm** used to predict binary outcomes (0 or 1). It models the probability of a class using a **sigmoid function** applied to a linear combination of input features.

## 🔹 What is the Sigmoid Function?

The **sigmoid function** maps any real value into the range (0,1).  
Formula:
```
σ(x) = 1 / (1 + e^(-x))
```
This makes it useful for representing probabilities.

## 🔹 What is scikit-learn (sklearn)?

`scikit-learn` is a widely used Python library for machine learning. It provides easy-to-use tools for regression, classification, clustering, and more. Here, we use its `LogisticRegression` to compare results with our manual implementation.

## 🔹 What are Weights and Biases?

- **Weights** represent the importance of each feature in predicting the outcome.  
- **Bias** is a constant that shifts the decision boundary.  
Together, they define the linear equation that feeds into the sigmoid function.

## 🔹 How is Accuracy Calculated?

Accuracy is the ratio of correct predictions to total predictions:
```
Accuracy = (Number of correct predictions) / (Total predictions)
```

In this project, we compare the accuracy of:
- Our manual logistic regression implementation
- scikit-learn’s built-in `LogisticRegression`
