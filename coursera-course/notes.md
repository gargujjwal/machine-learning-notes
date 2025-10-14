# Notes

## Week 3: Classification

### Classification

- Classification is a supervised learning algorithm where the output variable is a
  category, such as "red" or "blue" or "disease" and "no disease".
- Examples of classification problems include spam detection, sentiment analysis, and
  image recognition.
- These classifications such as "red" or "blue" are called **labels** or
  **classes** or **categories**.
  - Further we encode each class into a numerical representation, "yes" = 1,
    "no" = 0.
  - If there are only **two** classifications then we call it "binary classification"
    - "no" = 0, is called "**negative** class"
    - "yes" = 1, is called "**positive** class"

### Why can't we use Linear Regression for classification too?

![Why Linear Regression is Bad](./assets/week-2/why-linear-is-bad.png)

- Plotting linear regression line, with two classes, we can assume decision
  boundary to be the middle of the two classes (i.e. 0.5).
- Now adding just one more point towards one of the classes, the decision boundary
  shifts drastically.
- Thus, misclassifying the points. Hence, linear regression is not a good fit for
  classification problems.
- **Logistic Regression** is a better fit for classification problems. Particularly
  for _binary classification_ problems.

### Logistic Regression

![Logistic Regression](./assets/week-2/logistic-regression.png)

- Logistic regression tries to fit a **`S`** type curve onto your data points. It
  then outputs a **threshold value**, with which we can classify the points.
- The `S` curve, is called **Sigmoid Function**.

![Sigmoid Function](./assets/week-2/sigmoid-function.png)

- The sigmoid function is defined as:

  $$ g(z) = \frac{1}{1 + e^{-z}} $$

  where `e` is the base of the natural logarithm, and `z` is a linear combination
  of the input features.

- The output of the sigmoid function is always between 0 and 1, which makes it
  suitable for binary classification problems.
- Following linear regression equations, we have
    $$
        f_{\vec{w},b}(\vec{x}) = \vec{w} \cdot \vec{x} + b \\

        z = \vec{w} \cdot \vec{x} + b \\

        g(z) = \frac{1}{1 + e^{-z}} \\

        f_{\vec{w},b}(\vec{x}) = g(z) = \frac{1}{1 + e^{-(\vec{w} \cdot \vec{x} + b)}} \\
    $$
    "logistic regression"

#### Interpretation of logistic regression output

- The output of logistic regression is a value between 0 and 1, which can be
  interpreted as the **probability** of the input belonging to the positive class
  (i.e. class 1).
- For example:
  - `x` is "tumor size"
  - `y` is 0 (not malignant) or 1 (malignant)
  - $f_{\vec{w},b}(\vec{x}) = 0.7$ means there is a 70% chance that the tumor is
    malignant.
- $P(y = 0) + P(y = 1) = 1$
- Notation that can be found in research papers
  - $f_{\vec{w},b}(\vec{x}) = P(y = 1 | \vec{x}; \vec{w}, b)$
  - Its read as Probability of `y` being 1 given `x`, parameterized by `w` and `b`.

#### Decision Boundary

- To make a classification decision, we need to choose a **threshold** value.
- Commonly, a threshold of 0.5 is used.
- If the output of the logistic regression is greater than or equal to 0.5, we
  classify the input as belonging to the positive class (i.e. class 1).
- If the output is less than 0.5, we classify it as belonging to the negative
  class (i.e. class 0).

##### Examples of Decision Boundary

![Linear Decision Boundary](./assets/week-2/linear-decision-boundary.png)

- Assume, two features, $x_1$, $x_2$ plotted as such, and $y$ is either 0 or 1.
- `x` means $y=1$, and `O` means $y=0$
- The decision boundary can be found out by keeping $z = 0$
    $$
        z = \vec{w} \cdot \vec{x} + b = 0 \\
        z = x_1 + x_2 - 3 = 0 \\
        x_1 + x_2 = 3 \\
    $$
    where the last equation is of a straight line, which is the decision boundary.

![Non-Linear Decision Boundary](./assets/week-2/non-linear-decision-boundary.png)

- Consider $z = w_1 x_1^2 + w_2 x_2^2 + b$
    $$
        f_{\vec{w},b}(\vec{x}) = g(z) = \frac{1}{1 + e^{-(w_1 x_1^2 + w_2 x_2^2 + b)}} \\
        z = x_1^2 + x_2^2 - 1 = 0 \\
        x_1^2 + x_2^2 = 1   \tag{1}
    $$
    where equation 1, is an equation of a circle
- so $x_1^2 + x_2^2 \geq 1$, we can say $\hat{y} = 1$

#### Cost Function for Logistic Regression

##### Why Squared Error Cost function is not a good cost function ?

![Mean Squared Error Cost Function](./assets/week-2/mse-cost-function.png)

- In linear regression, we used the squared error cost function, which is defined
  as:
  $\frac{1}{2m}\sum_{i=1}^m {\hat{y}^i - y^i}^2$
  which gave us an convex (bow-shaped) figure. Gradient Descent was easily able
  to converge here due to one global minima.
- But if we apply same function to logisic regression, we get many local minimas,
  wherein our gradient descent will get stuck in one of the local minimas.

##### The Correct Logistic Function

$$
L(f_{\vec{w},b}(\vec{x}^{(i)}), y^{(i)}) = \begin{cases}
     -\log(f_{\vec{w},b}(\vec{x}^{(i)})) & \text{if } y^{(i)} = 1 \\
     -\log(1 - f_{\vec{w},b}(\vec{x}^{(i)})) & \text{if } y^{(i)} = 0
     \end{cases}
$$

![Logistic Loss Function, when y=0](assets/week-2/logistic-loss-function-y=0.png)

- When `y=0`, we want the cost to be low when $\hat{y}$ is close to 0, and high
  when $\hat{y}$ is close to 1.
- Thus, the cost function for `y=0` is defined as:
  $$
      \text{Cost}(\hat{y}, y) = -\log(1 - \hat{y}) \quad \text{when } y = 0 \\
  $$

![Logistic Loss Function, when y=1](./assets/week-2/logistic-loss-function-y=1.png)

- When `y=1`, we want the cost to be low when $\hat{y}$ is close to 1, and high
  when $\hat{y}$ is close to 0.
- Thus, the cost function for `y=1` is defined as:
  $$
      \text{Cost}(\hat{y}, y) = -\log(\hat{y}) \quad \text{when } y = 1 \\
  $$

![Logistic Loss Function Plot](./assets/week-2/logistic-loss-function.png)
![3D plot of Logistic Loss Function](./assets/week-2/3d-logistic-loss-plot.png)

##### Simplified Loss Function

What we wrote above if too complex to be coded, we can simplify the loss function
as follows
$$
    \text{Cost}(f_{\vec{w},b}(\vec{x}^i), y^i) = -y^i \log(f_{\vec{w},b}(\vec{x}^i))
     - (1 - y^i) \log(1 - f_{\vec{w},b}(\vec{x}^i)) \\
$$

- Why it works?
  - When `y=1`, the second term becomes 0, and we are left with the first term,
    which is the cost function for `y=1`.
  - When `y=0`, the first term becomes 0, and we are left with the second term,
    which is the cost function for `y=0`.

### The Problem of Overfitting & Underfitting

![Graph Representation of Overfitting & Underfitting](assets/week-2/overfitting-underfitting.png)

- Underfitting: When the model is too simple to capture the underlying
  patterns in the data. It has high bias and low variance.
- Overfitting: When the model is too complex and captures the noise in the data
  instead of the underlying patterns. It has low bias and high variance.
- Just right: When the model is just right and captures the underlying patterns in
  the data without capturing the noise. It has low bias and low variance.

#### How to overcome Overfitting

- Collect more training examples
  - ![More Data](./assets/week-2/addressing-overfitting-1.png)
- Select features to include/exclude
  - ![Feature Selection](./assets/week-2/addressing-overfitting-2.png)
- Regularization: Add a penalty term to the cost function to discourage
  large weights.
  - ![Regularization](./assets/week-2/addressing-overfitting-3.png)
  - As seen in the picture, adding more higher order polynomial expression
    will lead to more squiggly function. To avoid this we can make its
    corresponding weight extremely small

#### Cost Function with Regularization

- Intuition: We need some way to make weights of some features extremely low
  - Consider following scenario: The optimal function which will fit over your
    dataset is $w_1 x + w_2 x^2 + b$ while the function that your model generated
    is $w_1 x + w_2 x^2 + w_3 x^3 + w_4 x^4 + b$. Now we need some way to penalize
    $w_3$ and $w_4$. To do this we can add following to cost function
    $$
      \min_{\vec{w},b} \frac{1}{2m} \sum_{i=1}^{m} (f_{\vec{w},b}(\vec{x}^{(i)}) - y^{(i)})^2 + 1000 \omega_3^2 + 1000 \omega_4^2
    $$
    Doing this would force gradient descent to have extremely small value of $w_3$
    and $w_4$ which is exactly what we want
- **Why should I "regularize" b (bias)?**
  - We can regularize bias too, but it has little to no benefit on the function
    so we can do it or not do it

![Cost Function with Regularization](./assets/week-2/regularization.png)

Cost Function with Regularization Term
$$
  \min_{\vec{w},b} J(\vec{w},b) = \min_{\vec{w},b} \left[ \frac{1}{2m} \sum_{i=1}^{m} (f_{\vec{w},b}(\vec{x}^{(i)}) - y^{(i)})^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2 \right]
$$

- This is the L2 regularization term. Its job is to keep the model's weights ($w_j$)
 small. It adds a penalty to the cost function that is proportional to the square
 of the magnitude of the weights. This discourages the model from assigning too
 much importance to any single feature, which makes it simpler and less likely
 to overfit.
- The Greek letter $\lambda$ is a hyperparameter that you can tune. It controls
 the strength of the regularization penalty:

  - If $\lambda$=0, the penalty term disappears, and it becomes standard linear
   regression.
  - If $\lambda$ is very large, the model will prioritize keeping the weights
   small over fitting the data, which can lead to underfitting.

By minimizing both terms simultaneously, the model finds a balance between fitting
the data accurately and keeping itself simple enough to generalize well to new,
unseen data.

## Week 4: Neural Networks

### Why Now?

- In the past, neural networks were not very popular because they were difficult
  to train and required a lot of computational power.
- But now, with the advent of powerful GPUs and large datasets, neural networks
  have become very popular and are being used in a wide range of applications.

![Why Now Graph](./assets/week-4/why-now.png)

### NN Architecture

- Neural networks are composed of layers of interconnected nodes, called neurons.
- Each neuron takes in a set of inputs, applies a weight to each input, and
  then applies an activation function to the weighted sum of the inputs to produce
  an output.
- The first layer of the neural network is called the input layer, the last layer
  is called the output layer, and the layers in between are called hidden layers.

![Layers in NN](./assets/week-4/layers-in-nn.png)

![Arch of NN](./assets/week-4/nn-arch.png)

#### How Does NN work

- Each neuron in a layer is connected to every neuron in the next layer.
- The weights of these connections are learned during the training process.
- The output of each neuron in a layer is used as the input to the neurons in the
  next layer.
- The final output of the neural network is produced by the output layer.
- The neural network is trained using a process called backpropagation, which
  involves calculating the error between the predicted output and the actual
  output, and then adjusting the weights of the connections to minimize this error.
- This process is repeated for many iterations until the neural network
  converges to a set of weights that produce accurate predictions.

![Forward Propagation of NN Working](./assets/week-4/forward-propagation-nn-working.png)

> Note about notation used in picture, superscript sq bracket is used to denote
> layer number, subscript is used to denote neuron number in that layer.

![Notation in NN](./assets/week-4/notation.png)

## Model Training Steps

### Code

#### Step 1 - Creating the model

```python
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

model = Sequential([
  Dense(units=25, activation="sigmoid"),
  Dense(units=15, activation="sigmoid"),
  Dense(units=1, activation="sigmoid")
])
```

#### Step 2 - Specifying the loss function

```python
from tensorflow.keras.losses import BinaryCrossentropy

model.compile(loss=BinaryCrossentropy())
```

#### Step 3 - Training the model

```python
mode.fit(X, Y, epochs=100)
```

### Theory

#### Comparing Neural Network Training with Traditional Logistics Regression

Steps involved in training were as follows

1. specify how to compute output given input `x` and parameters `w`, `b`
   (define model) $f_{\vec{w},b}(\vec{x})=?$
   - Logistic Regression
     - `z = w @ x + b`
     - `f_x = 1 / (1 + np.exp(-z))`
   - Neural Network
     - `model = Sequential([ Dense(...), Dense(...) ])`

2. specify loss and cost
   - Logistic Regression
     - Logistic loss function
     - `loss = -y * np.log(f_x) - (1 - y) * np.log(1 - f_x)`
   - Neural Network
     - Binary Cross Entropy
     - `model.compile(loss = BinaryCrossentropy())`
3. Train on data to minimize $J(\vec{w}, b)$
   - Logistic Regression
     - `w = w - alpha * dj_dw`
     - `b = b - alpha * dj_db`

- Neural Network
  - `model.fit(X, y, epochs = 100)`

![Step 1 in Training Neural Network](./assets/step-1_training-neural-network.png)

![Step 2 in Training Neural Network](./assets/step-2_cost-function.png)

