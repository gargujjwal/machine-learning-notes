# Notes

## Ch - 2 Supervised vz Unsupervised Machine Learning

> Machine learning is the science of getting computers to learn without being explicitly
> programmed ~ Andrew NG

There are 3 main Machine Learning Algorithms:

1. Supervised Learning
2. Unsupervised Learning
3. Reinforcement Learning

- Some more are:

  1. Recommendation System Learning
  2. Hybrid learning problems
  3. Statistical Inference
  4. Learning Techniques

- Machine learning master - [Types of learning in ML](https://machinelearningmastery.com/types-of-learning-in-machine-learning/)

### Supervised Learning

- You provide examples to algorithms to help it learn from it and predict some
  output label `y`

#### Regression

- Regression model predicts a number from infinitely many possible numbers such as
  house prices etc
- We use **Regression** algo to predict quantitative (continous) data, data in
  numbers

#### Classification Algorithm

> In Classification algo, the learning algo has to make a prediction of a category
> all of a small set of possible outputs. Example: cat or dog ~ Andrew NG

- We use **Classification** algo to predict qualitative (categories/classes) data,
  data having different categories
- In classification, we define boundaries by drawing lines which divide the data
  into difference classes

<!-- TODO: Add local offline image -->

![Graph showing classification learning](https://lh7-rt.googleusercontent.com/docsz/AD_4nXdEee4iKUeq_HmcuU79jWcMxMd0p9G_EejMTT7r6zU0aLg0FtunGvxUh7emGC1YuaFNvFF6H6fZBjqCmv_4jLxYzFZkzzNlmLAKWtcnwvKNvLYQJhw9E0qc1h0HNufo7dHnSHMZtHRTe1RavB-IIMJt7gNx?key=IbqRKL5SySsVffR6LRm6IA)

| Application           | Regression | Classification |
| :-------------------- | :--------: | :------------: |
| Price of Stock        |     ✅     |       ❌       |
| Stock will Inc or Dec |     ❌     |       ✅       |
| Species of Plant      |     ❌     |       ✅       |
| Fake news or not      |     ❌     |       ✅       |
| Temperature on Sunday |     ✅     |       ❌       |

### Unsupervised Learning

> In unsupervised learning, data only comes with inputs `x`, but not outputs labels
> `y`. Algo has to find some structure or some pattern in the data. ~ Andrew NG

In **Unsupervised Learning**, we use algo to identify patterns in unlabelled data,
i.e. we didn't label whether the provided images is of _cat_ or _dog_, algo has to
identify patterns itself

![Graph showing diff bw Supervised & Unsupervised Learning](https://assets.extrahop.com/images/blogart/supervised-vs-unsupervised-ml.png)

#### Clustering Algorithm

> Group similar data points together

![Clustering Graph](https://media.geeksforgeeks.org/wp-content/uploads/merge3cluster.jpg)

#### Types of Unsupervised Learning

1. Anomaly Detection

   ![Graph showing Anomalies in sensor data](https://www.researchgate.net/publication/354943783/figure/fig3/AS:1074118376046596@1633101185697/Anomaly-detection-using-DBSCAN-algorithm-for-recorded-sensor-data.ppm)

   - used to detect **unusual events**
   - Example: Fraud detection in financial system, where unusual events, unusual
     transactions could be signs of fraud

2. Dimensionality Reduction

   ![Dimensionality Reduction image](https://miro.medium.com/v2/resize:fit:720/format:webp/1*kK4aMPHQ89ssFEus6RT4Yw.jpeg)

   - It takes a big dataset and compresses it to a much smaller dataset while losing
     as little information as possible

## Ch - 3 Regression Model

### Linear Regression Model

![Linear Regression Graph](https://doimages.nyc3.cdn.digitaloceanspaces.com/002Blog/Simple%20linear%20regression.png)

> Linear Regression is a **linear model**, e.g. a model that assumes a linear
> relationship between the input variables `x` & the single output variable `y`

Linear Regression model is a **supervised learning** model which predicts the single
output data `y` by fitting the input data `x` into a straight line in a graph

#### How `Linear Regression` Works

##### Terminology

- **Training Set**: Data used to train the model
- **`x`** = `input` variable feature
- **`y`** = `output` variable `target` variable
- **`m`** = total number of rows in the dataset
- **`(x, y)`** = single training example
- **$(x^i, y^i)$** = $i^{th}$ training example
- **$\hat{y}$** = predicted value of value y
- **`w`** = weight
- **`b`** = bias

##### Working

<!-- TODO: steal image from notes -->

- Input **features** and **output** targets are fed to the algorithm. The algo
  produces the function $f_{w,b}(x) = wx + b$
- The regression line (in red) is the function `f`

### Cost Function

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

- Squared Error Cost Function ~ Andrew NG

$$
J(w, b) = \frac{1}{2m}(\sum_{i=i}^m {\hat{y}^i - y^i})^2
$$

#### Visualizing Cost Function with both paramters `w`, `b`

![3D plot of Cost Function with `w` & `b`](./assets/costfunction-3dplot.png)

```python
def compute_cost(x, y, w, b):
    """
    Computes the cost function for linear regression.

    Args:
      x (ndarray (m,)): Data, m examples
      y (ndarray (m,)): target values
      w,b (scalar)    : model parameters

    Returns
        total_cost (float): The cost of using w,b as the parameters for linear regression
               to fit the data points in x and y
    """
    # number of training examples
    m = x.shape[0]

    cost_sum = 0
    for i in range(m):
        f_wb = w * x[i] + b
        cost = (f_wb - y[i]) ** 2
        cost_sum = cost_sum + cost
    total_cost = (1 / (2 * m)) * cost_sum

    return total_cost
```

![Cost Function with Contour Plot](./assets/constfunction-with-contour-plot.png)

##### Contour Plot

- This plot is useful to plot 3D plots in 2D, by horizontally dividing the 3D
  curve
