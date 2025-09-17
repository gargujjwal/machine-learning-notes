# Notes

There are 4 Machine Learning Algorithms

- Supervised Learning
  - You provide examples to algorithms to help it learn from it and predict some
    output label `y`

- Unsupervised Learning
  - **Clustering**: Group similar data points together
  - **Dimensionality Reduction**: Shrink your dataset to fewer columns losing
    minimum possible information possible
  - **Anomaly Detection**: Find unusual data points
- Recommender Systems
- Reinforcement Learning

## Terminology

- **Training Set**: Data used to train the model
- **`x`** = `input` variable feature
- **`y`** = `output` variable `target` variable
- **`m`** = total number of rows in the dataset
- **`(x, y)`** = single training example
- **$(x^i, y^i)$** = $i^{th}$ training example
- **$\hat{y}$** = predicted value of value y
- **`w`** = weight
- **`b`** = bias

## Supervised Learning

- You provide examples to algorithms to help it learn from it and predict some
  output label `y`

### Regression

- Regression model predicts numbers

#### Cost Function

- A cost function in machine learning that quantifies the error between a model's
  predicted outcomes and the actual values it is supposed to predict.
- The primary goal during model training is to minimize this cost function to
  improve the model's accuracy
- Example: Mean Squared Error (MSE), Mean Absolute Error (MAE), Root Mean Squared
  Error (RMSE), Logistic Regression Cost Function, etc

$$
MSE = \frac{1}{2m}\sum_{i=1}^m {\hat{y}^i - y^i}^2 \\
RMSE = \sqrt{MSE} \\
MAE = \frac{1}{n}\sum_{i=1}^m {\hat{y} - y}
$$

##### Squared Error Cost Function

$$
J(w, b) = \frac{1}{2m}(\sum_{i=i}^m {\hat{y}^i - y^i})^2
$$

### Classification

- Classification predicts between given labels
