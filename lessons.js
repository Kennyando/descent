// q.opts + q.a (index) = multiple choice. q.a as a list = typed answer. Never reuse or renumber a question id: progress is stored against it.
export const lessons = [
{ id: 0, title: 'NumPy warm-up', goal: 'The handful of NumPy tools the exercises use, compared with R.', ex: 'ex00',
  parts: [
    { h: 'How to use this lesson', b: `<p>Read it once, do the exercise, then come back when you need to look something up. You don't need to memorise it. Each later exercise also lists the functions it needs.</p><p>In the examples, the text after <code># →</code> is what you get.</p>` },
    { h: 'Arrays work like R vectors', b: `<p>Maths applies to every element, so you rarely need a loop.</p><pre>v = np.array([100, 400, 250])
v * 2            # → [200 800 500]
v - v.mean()     # → [-150.  150.    0.]
v ** 2           # → [ 10000 160000  62500]</pre><p>Powers use <code>**</code>, not <code>^</code>.</p>` },
    { h: 'Three traps coming from R', b: `<p><b>Counting starts at 0,</b> and a slice leaves out its end.</p><pre>v[0]             # → 100
v[0:2]           # → [100 400]
v[:2]            # → [100 400]
v[-1]            # → 250</pre><p>In R, <code>v[-1]</code> drops the first item. In Python it means the last item.</p>
<p><b>Arrays are shared, not copied.</b> After <code>b = a</code>, changing <code>b</code> in place also changes <code>a</code>. Use <code>b = a.copy()</code> to keep a separate version. Exercise 8 depends on this.</p>
<p><b><code>std()</code> divides by n.</b> R's <code>sd()</code> divides by n − 1, so the answers differ slightly.</p>` },
    { h: 'Tables, shapes and axis', b: `<p>A 2D array is a table: rows are videos and columns are features. <code>.shape</code> gives (rows, columns).</p><pre>X = np.array([[1, 10], [2, 20], [3, 60]])
X.shape          # → (3, 2)
X.shape[0]       # → 3
X[:, 1]          # → [10 20 60]
X[0]             # → [ 1 10]
X.T.shape        # → (2, 3)</pre><p><code>:</code> means "all of them", so <code>X[:, 1]</code> is every row of column 1. <code>.T</code> swaps rows and columns, like <code>t(X)</code> in R.</p>
<p><b>axis=0 goes down the rows and gives one answer per column.</b> Leave it out to get one answer for the whole table. A way to remember it: the size at position 0 disappears, so (<b>3</b>, 2) becomes (2,).</p><pre>X.mean(axis=0)   # → [ 2. 30.]
X.sum(axis=0)    # → [ 6 90]
X.sum()          # → 96</pre>` },
    { h: 'Matrix multiplication: @', b: `<p><code>*</code> multiplies matching elements. <code>@</code> is R's <code>%*%</code>: for each row, multiply by the weights and add up.</p><pre>w = np.array([2, 0.5])
X @ w            # → [ 7. 14. 36.]</pre><p>The first row is 1×2 + 10×0.5 = 7. The inner sizes must match: (3, <b>2</b>) @ (<b>2</b>,) gives (3,).</p>` },
    { h: 'Broadcasting: different shapes together', b: `<p>If you combine a table with one value per column, NumPy repeats that row for every row of the table. That is how you scale all the features in one line:</p><pre>X - X.mean(axis=0)   # subtracts each column's own mean</pre>` },
    { h: 'Filtering with True and False', b: `<pre>v > 200          # → [False  True  True]
v[v > 200]       # → [400 250]
(v > 200) * 1    # → [0 1 1]</pre><p>True counts as 1 and False as 0. Exercise 7 uses this to switch off the gradient where ReLU is off.</p>` },
    { h: 'R to NumPy', b: `<table><tr><th>R</th><th>NumPy</th></tr>
<tr><td><code>c(1, 2)</code></td><td><code>np.array([1, 2])</code></td></tr><tr><td><code>A %*% B</code></td><td><code>A @ B</code></td></tr><tr><td><code>t(A)</code></td><td><code>A.T</code></td></tr>
<tr><td><code>dim(A)</code></td><td><code>A.shape</code></td></tr><tr><td><code>colMeans(A)</code></td><td><code>A.mean(axis=0)</code></td></tr><tr><td><code>cbind(a, b)</code></td><td><code>np.column_stack([a, b])</code></td></tr>
<tr><td><code>diag(3)</code></td><td><code>np.eye(3)</code></td></tr><tr><td><code>solve(A, b)</code></td><td><code>np.linalg.solve(A, b)</code></td></tr><tr><td><code>which.min(v)</code></td><td><code>np.argmin(v)</code> (from 0)</td></tr>
<tr><td><code>order(v)</code></td><td><code>np.argsort(v)</code> (from 0)</td></tr><tr><td><code>pmax(0, v)</code></td><td><code>np.maximum(0, v)</code></td></tr><tr><td><code>rnorm(5)</code></td><td><code>rng.normal(size=5)</code></td></tr><tr><td><code>sample(5)</code></td><td><code>rng.permutation(5)</code> (0 to 4)</td></tr></table>
<p><code>rng</code> is a random generator you make once with <code>rng = np.random.default_rng(0)</code>. The 0 is the seed, like <code>set.seed(0)</code>.</p>` },
    { h: 'How to test your own code', b: `<p>Each exercise runs a set of tests, a bit like LeetCode. A failed one looks like this:</p><pre>FAIL  mse(np.array([3, 5]), np.array([4, 3]))
      expected: 2.5
      got:      5.0</pre><p>Here 5 is exactly double 2.5, and there are two numbers. So the code probably added up the errors instead of averaging them. Compare the two values before you change anything.</p>
<p>For your own code, nobody gives you the expected answers. These five checks cover most cases:</p>
<ol><li><b>A tiny case you can work out by hand.</b> Two rows, small whole numbers.</li><li><b>The shape.</b> 32 rows in should usually mean 32 predictions out.</li><li><b>An edge case.</b> An empty list, a zero, a single row, all values equal.</li><li><b>Something that must be true.</b> Perfect predictions give an error of 0. A training step should lower the loss.</li><li><b>A second method.</b> Compare with a library, or check a gradient by nudging the weight a little.</li></ol>
<p><code>assert</code> stops the program with your message if something is not true:</p><pre>def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)

y = np.array([4, 3])
assert np.isclose(mse(np.array([3, 5]), y), 2.5), "hand-worked case"
assert mse(y, y) == 0, "perfect predictions"</pre>
<p>Use <code>np.isclose</code> or <code>np.allclose</code> for decimals, not <code>==</code>. Computers round, so <code>0.1 + 0.2 == 0.3</code> is False.</p>
<p>Each exercise from 2 onwards has a place at the bottom to add your own tests. Write the call as text, then the answer you expect: <code>case("mse(y, y)", 0)</code>. Try adding one before you look at the solution.</p>` },
    { h: 'When something breaks', b: `<p>Print the shapes first: <code>print(X.shape, w.shape)</code>. An error containing "mismatch in its core dimension" or "could not be broadcast" means two shapes don't fit together.</p>` },
  ],
  qs: [
    { id: '0a', q: '<p>What does this print?</p><pre>v = np.array([5, 6, 7, 8])\nprint(v[1:3].sum())</pre>', a: ['13'], why: 'Positions 1 and 2 are 6 and 7. Counting starts at 0 and the end of the slice is left out.' },
    { id: '0b', q: '<p><code>X</code> has shape (100, 4). What is the shape of <code>X.mean(axis=0)</code>?</p>', opts: ['(4,)', '(100,)', '(100, 4)', 'A single number'], a: 0, why: 'axis=0 goes down the rows, leaving one mean per column.' },
    { id: '0c', q: '<p>Which is the NumPy version of R\'s <code>A %*% B</code>?</p>', opts: ['<code>A @ B</code>', '<code>A * B</code>', '<code>A.T</code>', '<code>A % B</code>'], a: 0, why: '<code>*</code> only multiplies matching elements.' },
    { id: '0d', q: '<p>What does this print?</p><pre>a = np.array([1, 2])\nb = a\nb += 10\nprint(a[0])</pre>', a: ['11'], why: '<code>b</code> is the same array as <code>a</code>, and <code>+=</code> changes it in place. <code>b = a.copy()</code> would have kept <code>a</code> safe.' },
    { id: '0e', q: '<p>What does this print?</p><pre>v = np.array([3, -1, 4])\nprint((v > 0).sum())</pre>', a: ['2'], why: 'The comparison gives [True, False, True], and True counts as 1.' },
    { id: '0f', q: '<p><code>X</code> is (50, 3) and <code>e</code> is (50,). Which one runs and gives one number per feature?</p>', opts: ['<code>X.T @ e</code>', '<code>X @ e</code>', '<code>X * e</code>', '<code>e.T @ X.T</code>'], a: 0, why: '(3, 50) @ (50,) gives (3,). This exact step is in the gradient formula.' },
    { id: '0g', q: '<p>What does this print?</p><pre>X = np.array([[1, 2], [3, 4], [5, 6]])\nprint(X.sum(axis=0)[1])</pre>', a: ['12'], why: 'axis=0 adds down each column, giving [9 12]. Position 1 is 12.' },
  ] },
{ id: 1, title: 'What you already know', goal: 'A quick check on the BT1101 ideas that deep learning is built from.',
  parts: [
    { h: 'You are closer than you think', b: `<p>A neural network is many small regressions stacked together. You have already met most of the parts, in R and under different names.</p>
<table><tr><th>In BT1101</th><th>In deep learning</th></tr>
<tr><td>Coefficients β₁, β₂…</td><td>Weights w</td></tr><tr><td>Intercept β₀</td><td>Bias b</td></tr>
<tr><td>Predictor columns</td><td>Features, or inputs</td></tr><tr><td>Sum of squared residuals</td><td>A loss function</td></tr>
<tr><td>Logistic regression</td><td>One neuron with a sigmoid</td></tr><tr><td>Interaction terms you add by hand</td><td>Interactions the hidden layers learn</td></tr></table>` },
    { h: 'How to use the quiz', b: `<p>Answer without looking anything up. If you miss one, read the explanation. It will come back in your reviews. You don't need your BT1101 notes: the explanations here are enough to carry on.</p>` },
  ],
  qs: [
    { id: '1a', q: '<p>A model predicts exam score as <code>40 + 5 × hours</code>. What does it predict for 6 hours?</p>', a: ['70'], why: '40 + 5 × 6 = 70. Here 40 is the intercept (bias) and 5 is the slope (weight).' },
    { id: '1b', q: '<p>What is a residual?</p>', opts: ['The actual value minus the predicted value', 'The slope of the fitted line', 'The part of the data held out for testing', 'The p-value of a coefficient'], a: 0, why: 'Training a network also starts from this gap between actual and predicted.' },
    { id: '1c', q: '<p>Your model has training R² of 0.98 and validation R² of 0.41. What is happening?</p>', opts: ['Overfitting', 'Underfitting', 'Multicollinearity, for certain', 'The validation set is too large'], a: 0, why: 'It fits the training data far better than new data, so it has learned noise as well as pattern.' },
    { id: '1d', q: '<p>Why keep a validation set?</p>', opts: ['To estimate performance on data the model has not seen', 'To give the model more rows to learn from', 'To make the coefficients significant', 'To remove outliers'], a: 0, why: 'Training error always flatters the model. Unseen data shows how it will really do.' },
    { id: '1e', q: '<p>In 5-fold cross-validation, how many times is each row used for validation?</p>', a: ['1', 'once', 'one'], why: 'Each row sits in exactly one fold, and each fold is the validation set once.' },
    { id: '1f', q: '<p>Logistic regression outputs a number between 0 and 1. Which function does that?</p>', opts: ['The sigmoid', 'The logarithm', 'The mean', 'The standard deviation'], a: 0, why: 'The sigmoid squeezes any number into the range 0 to 1. Lesson 5 uses it as a neuron.' },
    { id: '1g', q: '<p>Video type is one of: video, short, stream. With an intercept in the model, how many dummy variables do you need?</p>', a: ['2', 'two'], why: 'n levels need n − 1 dummies. The level left out becomes the baseline.' },
    { id: '1h', q: '<p>A classifier labels every video "not viral" and is 97% accurate. What is the best explanation?</p>', opts: ['Viral videos are rare, so accuracy hides the failure', 'It is an excellent model', 'It is overfitting', 'The threshold must be 0.97'], a: 0, why: 'If 97% of videos are not viral, always saying "no" scores 97% and finds nothing. Check the confusion matrix.' },
  ] },

{ id: 2, title: 'Regression as a model that learns', goal: 'See linear regression as three parts: a model, a loss and a way to improve.', ex: 'ex02',
  np: [['X @ w', 'multiply each row by the weights and add up'], ['np.mean(v)', 'average of all the elements'], ['np.ones(4)', '[1. 1. 1. 1.]'], ['np.column_stack([X, np.ones(len(X))])', 'X with a column of ones added on the right'], ['np.linalg.lstsq(A, y, rcond=None)[0]', 'the least-squares coefficients, like lm() in R'], ['v[:-1]', 'everything except the last item'], ['v[-1]', 'the last item']],
  parts: [
    { h: 'Every model has the same three parts', b: `<p><b>Model:</b> turns inputs into a prediction, using adjustable numbers called parameters.</p><p class="eq">ŷ = w₁x₁ + w₂x₂ + … + b</p>
<p><b>Loss:</b> one number for how wrong the predictions are. Lower is better. For regression we usually use mean squared error.</p><p class="eq">MSE = average of (ŷ − y)²</p>
<p><b>Optimiser:</b> changes the parameters to lower the loss. In R, <code>lm()</code> did this for you with a direct formula.</p><p>Deep learning keeps these three parts and swaps in a more flexible model.</p>` },
    { h: 'Be the optimiser', b: `<p>Move the line by hand until the loss is as low as you can get it. You are doing what training does.</p>`, viz: 'line' },
    { h: 'All rows at once', b: `<p>Put the data in a table <code>X</code> with one row per video and one column per feature. Then one line of NumPy predicts every row:</p><pre>y_hat = X @ w + b</pre>
<p><code>@</code> is matrix multiplication. If <code>X</code> has shape (100, 3), then <code>w</code> has shape (3,) and <code>y_hat</code> has shape (100,). Checking shapes catches most bugs.</p>` },
  ],
  qs: [
    { id: '2a', q: '<p>Predictions are 3 and 5. Actual values are 4 and 3. What is the MSE?</p>', a: ['2.5'], why: 'The errors are −1 and 2. Squared: 1 and 4. Their average is 2.5.' },
    { id: '2b', q: '<p>Which of these are <b>parameters</b>, the numbers that training changes?</p>', opts: ['w and b', 'x and y', 'ŷ and the loss', 'The number of rows'], a: 0, why: 'The data stays fixed. Training only adjusts the weights and the bias.' },
    { id: '2c', q: '<p><code>X</code> has shape (200, 5). What shape must <code>w</code> have for <code>X @ w</code> to give one prediction per row?</p>', opts: ['(5,)', '(200,)', '(200, 5)', '(1,)'], a: 0, why: 'One weight per feature. The inner sizes must match: (200, 5) @ (5,) gives (200,).' },
    { id: '2d', q: '<p>Why square the errors instead of just averaging them?</p>', opts: ['So positive and negative errors cannot cancel out', 'To make every error smaller', 'Because views are always positive', 'To turn it into classification'], a: 0, why: 'Errors of +10 and −10 average to zero, though both predictions are bad. Squaring also punishes big misses more.' },
    { id: '2e', q: '<p>What does this print?</p><pre>w = np.array([2, 1])\nx = np.array([3, 4])\nprint(x @ w)</pre>', a: ['10'], why: '3×2 + 4×1 = 10.' },
  ] },

{ id: 3, title: 'Ridge and overfitting', goal: 'Control a flexible model by charging it for large weights.', ex: 'ex03',
  np: [['X.mean(axis=0)', 'mean of each column'], ['X.std(axis=0)', 'standard deviation of each column'], ['n, k = X.shape', 'n rows and k columns'], ['X.T @ X', 'a (k, k) table from the (n, k) data'], ['np.eye(3)', '3 × 3 table with ones on the diagonal'], ['np.linalg.solve(A, c)', 'the w for which A @ w equals c'], ['np.argmin(v)', 'position of the smallest value']],
  parts: [
    { h: 'Flexible models memorise', b: `<p>With enough parameters, a model can pass through every training point, noise included. The clue is often very large weights that cancel each other out between the points.</p>` },
    { h: 'Ridge adds a price', b: `<p class="eq">loss = MSE + λ × (w₁² + w₂² + …)</p><p>λ (lambda) sets the price. With λ = 0 you get ordinary regression. As λ grows, the weights shrink towards zero and the curve gets smoother. Too large, and the model underfits.</p>
<p>λ is a <b>hyperparameter</b>: you choose it, and training does not change it. Pick the value with the lowest <b>validation</b> error. On training error alone, λ = 0 always wins.</p>`, viz: 'ridge' },
    { h: 'The formula behind it', b: `<p>With scaled features, the best weights solve this set of equations. Exercise 3 uses it:</p><p class="eq">(XᵀX/n + λI) w = Xᵀ(y − b)/n</p>
<p><b>Without λ</b>, this is what <code>lm()</code> solves. Xᵀ(y − b) measures how strongly each feature moves with y, and XᵀX accounts for features that overlap.</p>
<p><b>λI</b> adds λ to the diagonal. With one scaled feature it becomes w = (slope without penalty) / (1 + λ). So λ = 1 halves the weight.</p><p>You don't need to derive this. Knowing what each part does is enough.</p>` },
    { h: 'Two practical rules', b: `<p><b>Scale your features first.</b> Duration in seconds needs a tiny weight and duration in hours a big one, so the penalty would treat them differently for no good reason.</p><p><b>Do not penalise the bias.</b> It only sets the overall level.</p>
<p>In scikit-learn, <code>Ridge(alpha=…)</code> uses the <i>sum</i> of squared errors, so its alpha is not on the same scale as λ here. In neural networks the same idea is called <b>weight decay</b>.</p>` },
    { h: 'Why it matters for your predictor', b: `<p>Ridge will be your baseline. If a neural network cannot beat it on unseen videos, use ridge.</p>` },
  ],
  qs: [
    { id: '3a', q: '<p>MSE is 2, the weights are 2 and 1, and λ = 0.5. What is the ridge loss?</p>', a: ['4.5'], why: 'The penalty is 0.5 × (2² + 1²) = 2.5. Then 2 + 2.5 = 4.5.' },
    { id: '3b', q: '<p>You raise λ from 0. What happens to the <b>training</b> MSE?</p>', opts: ['It stays the same or goes up', 'It always goes down', 'It becomes zero', 'It becomes negative'], a: 0, why: 'You are pulling the model away from its best training fit. The hope is that the validation error falls.' },
    { id: '3c', q: '<p>How should you choose λ?</p>', opts: ['Lowest validation error', 'Lowest training error', 'Lowest test error, after trying many values', 'Always use 1'], a: 0, why: 'Training error would always pick λ = 0. Choosing on the test set means you no longer have a fair final score.' },
    { id: '3d', q: '<p>Training error and validation error are both high. What should you try?</p>', opts: ['A smaller λ or a more flexible model', 'A larger λ', 'Fewer features', 'Stopping earlier'], a: 0, why: 'High error on both is underfitting. The other three all restrict the model further.' },
    { id: '3e', q: '<p>What is ridge-style shrinking of the weights called in neural networks?</p>', opts: ['Weight decay', 'Backpropagation', 'Batching', 'Activation'], a: 0, why: 'In PyTorch it is the <code>weight_decay</code> setting on the optimiser.' },
  ] },

{ id: 4, title: 'Gradient descent', goal: 'Learn parameters by repeatedly stepping downhill.', ex: 'ex04',
  np: [['X @ w + b - y', 'the error for every row'], ['X.T @ e', 'one total per feature: feature × error, added up'], ['e.mean()', 'average error'], ['len(y)', 'number of rows']],
  parts: [
    { h: 'Why not use a formula?', b: `<p>Linear regression has an exact formula for the best weights. Neural networks do not. So we start somewhere and improve step by step.</p>` },
    { h: 'The rule', b: `<p>The <b>gradient</b> is the slope of the loss for each parameter. It points uphill, so step the other way:</p><p class="eq">w ← w − η × ∂L/∂w</p><p>η (eta) is the <b>learning rate</b>, or step size. Near the bottom the slope gets small, so the steps shrink by themselves.</p>` },
    { h: 'Try breaking it', b: `<p>This loss is (w − 3)², so the best w is 3. Try learning rates of 0.02, 0.1, 0.9 and 1.04.</p>`, viz: 'gd' },
    { h: 'The gradient for regression', b: `<p>With error e = ŷ − y for each row:</p><p class="eq">∂L/∂w = (2/n) Xᵀe  and  ∂L/∂b = 2 × average(e)</p><p>The 2 comes from squaring: the slope of e² is 2e.</p>
<p><b>By hand.</b> Two rows with x = 1 and 2, targets 3 and 5, starting from w = 0 and b = 0:</p>
<table><tr><th>x</th><th>y</th><th>ŷ</th><th>e = ŷ − y</th><th>x × e</th></tr><tr><td>1</td><td>3</td><td>0</td><td>−3</td><td>−3</td></tr><tr><td>2</td><td>5</td><td>0</td><td>−5</td><td>−10</td></tr></table>
<p>The last column adds up to −13, so ∂L/∂w = (2/2) × −13 = <b>−13</b>. The average error is −4, so ∂L/∂b = <b>−8</b>. Both are negative, so both parameters should go up.</p>
<p><b>Why the transpose?</b> Xᵀ turns each feature into a row. So <code>X.T @ e</code> does that "multiply and add up" for every feature at once: (k, n) @ (n,) gives (k,), one number per weight.</p>
<p><b>Update w and b together.</b> Find both gradients first. If you change w and then work out b's gradient, it is no longer for the same point.</p>
<p>Scaling matters here too. If one feature is thousands of times bigger than another, no single learning rate suits both.</p>` },
  ],
  qs: [
    { id: '4a', q: '<p>Loss = (w − 3)², w = 0, learning rate 0.1. The gradient is 2(w − 3). What is w after one step?</p>', a: ['0.6'], why: 'The gradient is −6. Then w = 0 − 0.1 × (−6) = 0.6.' },
    { id: '4b', q: '<p>The gradient for a weight is positive. Which way does gradient descent move it?</p>', opts: ['Down', 'Up', 'It does not move', 'It depends on the bias'], a: 0, why: 'A positive slope means that raising w raises the loss, so we lower w.' },
    { id: '4c', q: '<p>Your loss goes 5, 40, 900, nan. What should you try first?</p>', opts: ['Lower the learning rate', 'Raise the learning rate', 'Train for longer', 'Add more layers'], a: 0, why: 'Each step is overshooting by more than the last. Unscaled features can cause this too.' },
    { id: '4d', q: '<p>The loss falls smoothly but is still dropping after 1,000 steps. What is the most likely fix?</p>', opts: ['A higher learning rate or more steps', 'A much smaller learning rate', 'Removing the bias', 'Reshuffling the columns'], a: 0, why: 'It is heading the right way, only slowly.' },
    { id: '4e', q: '<p>What does this print?</p><pre>w = 10.0\nfor _ in range(2):\n    w = w - 0.5 * w\nprint(w)</pre>', a: ['2.5'], why: '10 → 5 → 2.5. Each step takes away half of what is left.' },
  ] },

{ id: 5, title: 'A single neuron', goal: 'Turn regression into a neuron by adding an activation.', ex: 'ex05',
  np: [['np.exp(-z)', 'e to the power −z, for each element'], ['np.log(p)', 'natural log of each element'], ['np.mean(v)', 'average'], ['X.T @ (p - y)', 'one total per feature']],
  parts: [
    { h: 'Two steps', b: `<p class="eq">z = w₁x₁ + w₂x₂ + b, then a = f(z)</p><p>The first step is linear regression. The second passes the result through an <b>activation function</b> f. If f is the sigmoid, you have logistic regression. So you already know a one-neuron network.</p>` },
    { h: 'What w and b do', b: `<p>The weight sets how sharp the switch is, and in which direction. The bias shifts where it happens.</p>`, viz: 'neuron' },
    { h: 'The two activations to know', b: `<table><tr><th>Name</th><th>Formula</th><th>Use</th></tr><tr><td>Sigmoid</td><td>1 / (1 + e⁻ᶻ)</td><td>Output layer, for a yes/no probability</td></tr><tr><td>ReLU</td><td>max(0, z)</td><td>Hidden layers, by default</td></tr></table>
<p>A regression output, like your views target, uses <b>no</b> activation, so it can take any value.</p>` },
    { h: 'A loss for probabilities', b: `<p>For yes/no targets, use <b>cross-entropy</b>. It is small when the model is confident and right, and very large when it is confident and wrong.</p><p class="eq">L = −[y log(p) + (1 − y) log(1 − p)]</p><p>With a sigmoid, the gradient is very neat: <b>∂L/∂z = p − y</b>. That is prediction minus truth, just like regression. The sigmoid's slope cancels out when you work through the algebra, so it is fine to take this one as given.</p>` },
  ],
  qs: [
    { id: '5a', q: '<p>Weights are 2 and −1, bias is 1, inputs are 1 and 3. With a sigmoid activation, what is the output?</p>', a: ['0.5'], why: 'z = 2×1 − 1×3 + 1 = 0, and sigmoid(0) = 0.5.' },
    { id: '5b', q: '<p>What is ReLU(−4)?</p>', a: ['0'], why: 'max(0, −4) = 0.' },
    { id: '5c', q: '<p>You are predicting log views, which can be any number. Which output activation should you use?</p>', opts: ['None', 'Sigmoid', 'ReLU', 'Whichever trains fastest'], a: 0, why: 'A sigmoid would trap predictions between 0 and 1. ReLU would block negative ones.' },
    { id: '5d', q: '<p>The model says p = 0.9 and the true label is 1. With sigmoid and cross-entropy, what is ∂L/∂z?</p>', a: ['-0.1', '−0.1'], why: 'p − y = 0.9 − 1 = −0.1. It is small because the model is nearly right.' },
    { id: '5e', q: '<p>Which mistake does cross-entropy punish most, if the true label is 1?</p>', opts: ['p = 0.01', 'p = 0.4', 'p = 0.6', 'p = 0.99'], a: 0, why: '−log(0.01) is about 4.6, while −log(0.4) is about 0.9. Confident and wrong is expensive.' },
  ] },

{ id: 6, title: 'Multi-layer networks', goal: 'Stack neurons so the model can learn curves and interactions.', ex: 'ex06',
  np: [['np.maximum(0, z)', 'swaps every negative for 0. Not np.max, which returns one number'], ['rng.normal(0, 0.1, (4, 8))', '4 × 8 random numbers, mean 0, sd 0.1'], ['np.zeros(8)', 'eight zeros'], ['W.size', 'how many numbers are in W'], ['sum(p.size for p in params)', 'adds up the sizes of several arrays']],
  parts: [
    { h: 'A layer is many neurons side by side', b: `<p>Each neuron in a layer sees the same inputs but has its own weights. Stack the weights into a matrix and the whole layer is one line:</p><pre>H = np.maximum(0, X @ W1 + b1)   # hidden layer
y_hat = H @ W2 + b2              # output layer</pre><p>A network like this is a <b>multi-layer perceptron</b> (MLP).</p>` },
    { h: 'Why the activation is essential', b: `<p>Without an activation, two linear layers collapse into one: (XW₁)W₂ = X(W₁W₂). A 50-layer network with no activations is still just linear regression.</p>` },
    { h: 'Bends add up to curves', b: `<p>One ReLU unit makes one bend. Add several with different positions and slopes, and you can build almost any curve. Here the bends are evenly spaced; training would choose where to put them.</p>`, viz: 'relu' },
    { h: 'Interactions for free', b: `<p>In R you wrote <code>Salary*Location</code> to let one feature change the effect of another. Hidden units mix features before the bend, so the network can find such effects itself. For your data, a late upload hour might matter for shorts but not for streams.</p>
<p>The price is more parameters, so it needs more data and overfits more easily.</p>` },
    { h: 'Counting parameters', b: `<p>A layer from n inputs to m outputs has <b>n × m weights plus m biases</b>.</p>` },
  ],
  qs: [
    { id: '6a', q: '<p>A network has 4 inputs, 8 hidden units and 1 output, with biases. How many parameters does it have?</p>', a: ['49'], why: 'First layer: 4×8 + 8 = 40. Second layer: 8×1 + 1 = 9. Total 49.' },
    { id: '6b', q: '<p>You remove every activation from a 10-layer network. What is left?</p>', opts: ['A linear model', 'A deeper, stronger model', 'Logistic regression', 'A model that cannot run'], a: 0, why: 'Multiplying matrices together just gives another matrix.' },
    { id: '6c', q: '<p><code>X</code> is (32, 4) and <code>W1</code> is (4, 8). What is the shape of <code>X @ W1</code>?</p>', opts: ['(32, 8)', '(4, 4)', '(8, 32)', '(32, 4)'], a: 0, why: 'The inner 4s match and disappear: 32 rows, each with 8 hidden values.' },
    { id: '6d', q: '<p>What does this print?</p><pre>z = np.array([-1, 2, 0, 3])\nprint(np.maximum(0, z).sum())</pre>', a: ['5'], why: 'ReLU gives [0, 2, 0, 3], which sums to 5.' },
    { id: '6e', q: '<p>You have 400 training videos. Which network is the most sensible start?</p>', opts: ['One hidden layer of 16 units', 'Five hidden layers of 512 units', 'One hidden layer of 5,000 units', 'As big as your laptop can hold'], a: 0, why: 'Small data calls for a small model. Grow it only while validation error keeps improving.' },
  ] },

{ id: 7, title: 'Backpropagation', goal: 'Find every gradient in one backward pass, using the chain rule.', ex: 'ex07',
  np: [['W.T', 'rows and columns swapped'], ['(Z > 0)', 'True where the unit is on. Multiplying by it keeps or zeroes a value'], ['d.sum(axis=0)', 'total of each column'], ['A * B', 'element by element, same shapes'], ['A @ B', 'matrix multiplication'], ['zip(params, grads)', 'loops over two lists in pairs']],
  parts: [
    { h: 'The problem', b: `<p>Gradient descent needs ∂L/∂w for every weight. You could nudge each weight and measure the loss, but a network with a million weights would need a million extra runs per step.</p>` },
    { h: 'The chain rule', b: `<p>If w affects z, z affects a, and a affects L, multiply the local slopes along the path:</p><p class="eq">∂L/∂w = ∂L/∂a × ∂a/∂z × ∂z/∂w</p><p>Work from the loss backwards and each step reuses the one before. That is all backpropagation is.</p>` },
    { h: 'Watch it flow', b: `<p>One ReLU neuron with input x = 2 and target y = 1. Read the forward column down, then the backward column up. Then make z negative.</p>`, viz: 'backprop' },
    { h: 'Two layers, with real numbers', b: `<p>Now two rows, one input, two hidden units and one output. Follow it with a finger; every number is small.</p>
<p><b>1. Forward.</b></p><pre>X = np.array([[1], [2]])
y = np.array([[2], [5]])
W1 = np.array([[1, -2]])
b1 = np.array([0, 3])
W2 = np.array([[2], [1]])
Z = X @ W1 + b1
Z  # → [[ 1 1] [ 2 -1]]
H = np.maximum(0, Z)
H  # → [[1 1] [2 0]]
y_hat = H @ W2
y_hat  # → [[3] [4]]</pre><p>Unit 2 is off in row 2, because its z is −1. The errors are +1 and −1.</p>
<p><b>2. Signal at the output.</b> The slope of the MSE for each prediction, 2 × error / 2 rows:</p><pre>d_out = 2 * (y_hat - y) / 2
d_out  # → [[ 1.] [-1.]]</pre>
<p><b>3. Output weights: input × signal, added over the rows.</b> The inputs to this layer are H. For unit 1: 1×1 + 2×(−1) = −1. For unit 2: 1×1 + 0×(−1) = 1.</p><pre>H.T @ d_out  # → [[-1.] [ 1.]]</pre>
<p><b>4. Share the signal with the hidden units.</b> A unit affected the output through its weight in W2, so it gets the signal times that weight: 2 for unit 1, and 1 for unit 2. Then ReLU blocks it wherever the unit was off.</p><pre>d_out @ W2.T  # → [[ 2. 1.] [-2. -1.]]
d_hid = (d_out @ W2.T) * (Z > 0)
d_hid  # → [[ 2. 1.] [-2. 0.]]</pre><p>The −1 became 0, because unit 2 was off in row 2.</p>
<p><b>5. Hidden weights: the same rule as step 3.</b> The inputs to this layer are X. For unit 1: 1×2 + 2×(−2) = −2.</p><pre>X.T @ d_hid  # → [[-2. 1.]]</pre>
<p><b>6. Biases.</b> A bias is added to every row, as if its input were always 1. So its gradient is the signal added up over the rows:</p><pre>d_hid.sum(axis=0)  # → [0. 1.]</pre>` },
    { h: 'The same thing as a recipe', b: `<pre># forward
Z = X @ W1 + b1
H = np.maximum(0, Z)
y_hat = H @ W2 + b2

# backward (n rows, MSE loss)
d_out = 2 * (y_hat - y) / n
gW2 = H.T @ d_out
gb2 = d_out.sum(axis=0)
d_hid = (d_out @ W2.T) * (Z > 0)
gW1 = X.T @ d_hid
gb1 = d_hid.sum(axis=0)</pre><p>Two checks: each gradient has the <b>same shape as its parameter</b>, and each weight gradient is <b>the layer's input times the signal coming back</b>.</p><p>In the exercise you write this one small piece at a time. Try to explain each line to yourself before you code it.</p>` },
    { h: 'Vanishing gradients', b: `<p>The sigmoid's slope is never above 0.25. Multiply many of those together and the early layers get almost no signal. ReLU's slope is 1 when it is on, which is one reason it is the default.</p>` },
  ],
  qs: [
    { id: '7a', q: '<p>Prediction = w × x, loss = (prediction − y)². With w = 2, x = 3 and y = 5, what is ∂L/∂w?</p>', a: ['6'], why: 'The prediction is 6 and the error is 1. Then 2 × 1 × 3 = 6.' },
    { id: '7b', q: '<p>For one row, a ReLU unit has z = −2. What gradient reaches its incoming weights from that row?</p>', a: ['0'], why: 'ReLU is flat below zero, so its slope there is 0 and the signal is blocked.' },
    { id: '7c', q: '<p><code>W1</code> has shape (4, 8). What is the shape of its gradient?</p>', opts: ['(4, 8)', '(8, 4)', '(32, 8)', 'A single number'], a: 0, why: 'There is one slope per weight, so the shapes always match.' },
    { id: '7d', q: '<p>Why is backpropagation fast?</p>', opts: ['It reuses results as it moves backwards', 'It skips most of the weights', 'It estimates slopes at random', 'It avoids the forward pass'], a: 0, why: 'One backward pass costs about as much as a few forward passes, however many weights there are.' },
    { id: '7e', q: '<p>What is backpropagation\'s job, compared with gradient descent?</p>', opts: ['Backprop computes the gradients and gradient descent uses them', 'They are the same thing', 'Backprop updates the weights and gradient descent computes the loss', 'Backprop is only for testing'], a: 0, why: 'In PyTorch these are two separate lines: <code>loss.backward()</code>, then <code>opt.step()</code>.' },
    { id: '7f', q: '<p>The signal at the output is 3 for one row. A hidden unit has output weight 2, and its z is 5. What signal reaches its z?</p>', a: ['6'], why: '3 × 2 = 6, and ReLU lets it through because z is above 0. With z = −5 it would be 0.' },
  ] },

{ id: 8, title: 'Training well', goal: 'Use batches, learning rates and early stopping to get a model that works on new data.', ex: 'ex08',
  np: [['rng.permutation(10)', 'the numbers 0 to 9 in random order'], ['range(0, 10, 4)', '0, 4, 8: where each batch starts'], ['order[4:8]', 'items 4 to 7. Going past the end is safe'], ['weights.copy()', 'a separate copy that later updates cannot change']],
  parts: [
    { h: 'Mini-batches', b: `<p>Computing the gradient on all the data for every step is slow. Instead, shuffle the rows, cut them into <b>batches</b>, and take one step per batch. One pass through all the data is an <b>epoch</b>.</p>`, viz: 'batch' },
    { h: 'Adam', b: `<p>Plain gradient descent uses one learning rate for everything. <b>Adam</b> adapts the step size for each parameter and smooths out noisy gradients. It is a good default. Start with a learning rate of 0.001.</p>` },
    { h: 'Read the two curves', b: `<p>Plot the training loss and validation loss for each epoch.</p><table><tr><th>What you see</th><th>What to do</th></tr><tr><td>Both high and flat</td><td>Bigger model, better features or a higher learning rate</td></tr><tr><td>Training falls, validation rises</td><td>Overfitting: stop earlier, use weight decay or get more data</td></tr><tr><td>Loss jumps around or explodes</td><td>Lower the learning rate</td></tr><tr><td>Both still falling</td><td>Train for longer</td></tr></table>` },
    { h: 'Early stopping', b: `<p>Save the weights whenever the validation loss reaches a new low. If it has not improved for a set number of epochs (the <b>patience</b>), stop and go back to the saved weights.</p>` },
    { h: 'Three sets, three jobs', b: `<p><b>Training</b> fits the weights. <b>Validation</b> picks settings and when to stop. <b>Test</b> is used once, at the end. Work out the scaling mean and standard deviation from the training rows only. Otherwise information leaks in from the other sets.</p>` },
  ],
  qs: [
    { id: '8a', q: '<p>You have 1,000 training rows, a batch size of 50 and 5 epochs. How many update steps is that?</p>', a: ['100'], why: '1,000 / 50 = 20 steps per epoch, and 20 × 5 = 100.' },
    { id: '8b', q: '<p>Validation loss by epoch: 0.9, 0.6, 0.5, 0.55, 0.6, 0.7. Which epoch\'s weights do you keep, counting from 1?</p>', a: ['3', 'epoch 3'], why: 'The lowest validation loss, 0.5, is at epoch 3.' },
    { id: '8c', q: '<p>You compute the mean and standard deviation on the full dataset, then split it. What is wrong?</p>', opts: ['The training data now contains information about the test rows', 'Nothing', 'The mean will be zero', 'The batches will be too large'], a: 0, why: 'This is data leakage. Fit the scaler on the training rows and apply it to the others.' },
    { id: '8d', q: '<p>Compared with using the full dataset, what is a small batch like?</p>', opts: ['Cheaper but noisier steps', 'Slower but exact steps', 'It cannot overfit', 'It needs no learning rate'], a: 0, why: 'Each step uses a rough estimate of the gradient, but you get many more steps for the same work.' },
    { id: '8e', q: '<p>You tried 60 settings and picked the one with the best <b>test</b> score. What is true of that score?</p>', opts: ['It is probably too optimistic', 'It is a fair estimate', 'It is too pessimistic', 'It equals the training score'], a: 0, why: 'With 60 tries, one can look good by luck. Choose on validation and use the test set once.' },
  ] },

{ id: 9, title: 'PyTorch basics', goal: 'Rebuild your NumPy network in PyTorch and recognise every line.', ex: 'ex09', laptop: true,
  parts: [
    { h: 'What PyTorch gives you', b: `<p>A <b>tensor</b> is like a NumPy array that can also record how it was computed. PyTorch uses that record to run backpropagation for you. This is called <b>autograd</b>.</p><pre>w = torch.tensor(2.0, requires_grad=True)
loss = (w * 3 - 5) ** 2
loss.backward()
print(w.grad)   # tensor(6.), your answer from lesson 7</pre>` },
    { h: 'The model', b: `<pre>model = nn.Sequential(
    nn.Linear(4, 16),   # X @ W + b
    nn.ReLU(),
    nn.Linear(16, 1),
)</pre>` },
    { h: 'The loop to memorise', b: `<pre>opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoch in range(100):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()              # 1. clear old gradients
        loss = loss_fn(model(xb), yb)  # 2. forward
        loss.backward()              # 3. backprop
        opt.step()                   # 4. update</pre><p>Those four steps are the same ones you wrote by hand in lessons 4 and 7.</p>` },
    { h: 'Three classic bugs', b: `<p><b>No <code>zero_grad()</code>.</b> Gradients add up across steps, so your updates use old information.</p>
<p><b>Shape mismatch.</b> If predictions are (32, 1) and targets are (32,), broadcasting compares every prediction with every target. PyTorch warns you but keeps going. Make targets (32, 1).</p>
<p><b>Wrong mode for evaluation.</b> Use <code>model.eval()</code> and <code>with torch.no_grad():</code>. The first switches off training-only behaviour such as dropout, and the second skips recording gradients.</p>` },
  ],
  qs: [
    { id: '9a', q: '<p>What is the right order inside the loop?</p>', opts: ['zero_grad, forward, backward, step', 'step, forward, backward, zero_grad', 'forward, step, backward, zero_grad', 'backward, forward, zero_grad, step'], a: 0, why: 'Clear, predict and measure, find the slopes, then update.' },
    { id: '9b', q: '<p>Which line runs backpropagation?</p>', opts: ['<code>loss.backward()</code>', '<code>opt.step()</code>', '<code>model(xb)</code>', '<code>opt.zero_grad()</code>'], a: 0, why: 'It fills in <code>.grad</code> for each parameter. <code>opt.step()</code> then uses those values.' },
    { id: '9c', q: '<p>A batch of shape (32, 4) goes through <code>nn.Linear(4, 8)</code>. What comes out?</p>', opts: ['(32, 8)', '(4, 8)', '(8, 32)', '(32, 4)'], a: 0, why: 'It works on the last dimension and keeps the 32 rows.' },
    { id: '9d', q: '<p>What does this print?</p><pre>w = torch.tensor(1.0, requires_grad=True)\n(w * 4).backward()\n(w * 4).backward()\nprint(w.grad.item())</pre>', a: ['8', '8.0'], why: 'Each call adds 4. Nothing cleared the gradient in between, which is why the loop needs <code>zero_grad()</code>.' },
    { id: '9e', q: '<p>Fill in the blank, to skip recording gradients during evaluation:</p><pre>with torch.______():</pre>', a: ['no_grad', 'inference_mode', 'no_grad()', 'inference_mode()'], why: '<code>torch.no_grad()</code> saves memory and time. <code>torch.inference_mode()</code> also works.' },
  ] },

{ id: 10, title: 'Designing your YouTube predictor', goal: 'Turn "will this video do well?" into a target, features and a fair test.', ex: 'ex10',
  np: [['np.interp(1, [0, 2], [0, 100])', '50.0: reads a value off the straight line between known points'], ['np.r_[0, ages]', 'ages with a 0 added at the front'], ['np.nan', 'a missing value, like NA in R'], ['np.median(v)', 'middle value'], ['np.log2(v)', 'log base 2'], ['np.argsort(times)', 'positions that would sort the array, like order() in R'], ['order[:a], order[a:b], order[b:]', 'three pieces: start, middle and end']],
  parts: [
    { h: 'Pick the target carefully', b: `<p>If you predict raw views, the model mostly learns which channels are big. Compare each video with what is normal for its channel instead:</p><p class="eq">target = log₂(views at 24 h ÷ channel's usual views at 24 h)</p><p>0 means normal, 1 means double and −1 means half. The log stops one viral video from dominating the loss.</p>`, viz: 'target' },
    { h: 'Only use what you know at upload', b: `<p><b>Fine:</b> title, length, upload hour and day, format, and the channel's <i>earlier</i> results.</p><p><b>Leakage:</b> likes, comments, or a channel median that includes this video or later ones. Those would look great in testing and be missing when you need a real prediction.</p>
<p>A second model could later take the views at 1 hour as an input and predict 24 hours. That is a different, easier question.</p>` },
    { h: 'Why your current database is not enough', b: `<p><code>youtube.db</code> has one view count per video, all read on the same day. A 3-year-old video and a 3-day-old one cannot be compared, and nothing says what either had after 24 hours. That is why the hourly collector exists.</p>
<p>Its readings will not land on exactly 24 hours, so estimate the value from the readings just before and after.</p>` },
    { h: 'Split by time', b: `<p>Train on older videos, validate on newer ones and test on the newest. A random split would let the model learn from the future.</p>` },
    { h: 'Beat the simple models', b: `<ol><li>Always predict 0, meaning "normal for this channel".</li><li>Ridge on simple features.</li><li>A small MLP with three outputs: 1 hour, 24 hours and 7 days.</li></ol><p>Compare them using mean absolute error on the test set. If the MLP does not win, that is still a real finding. A lot of what makes a video take off is not in its title or length.</p><p>Lesson 11 puts all of this together.</p>` },
  ],
  qs: [
    { id: '10a', q: '<p>A channel usually gets 200,000 views in 24 hours. A new video gets 800,000. What is the log₂ target?</p>', a: ['2'], why: '800,000 / 200,000 = 4, and log₂(4) = 2.' },
    { id: '10b', q: '<p>Which feature leaks if you are predicting at upload time?</p>', opts: ['Number of likes after 24 hours', 'Upload hour', 'Title length', 'Whether it is a short'], a: 0, why: 'It does not exist yet when you make the prediction.' },
    { id: '10c', q: '<p>How should you split the videos?</p>', opts: ['Oldest for training, newest for testing', 'At random', 'Biggest channels for training', 'Most-viewed videos for testing'], a: 0, why: 'That matches real use: learn from the past, predict the future.' },
    { id: '10d', q: '<p>Your MLP has a test error of 0.91, ridge has 0.88 and "always 0" has 1.10. What should you conclude?</p>', opts: ['The features help, but the network adds nothing over ridge yet', 'The MLP is best', 'Nothing works', 'The test set must be wrong'], a: 0, why: 'Both beat the simple guess, so there is signal. Ridge is simpler and slightly better, so use it until the MLP earns its place.' },
    { id: '10e', q: '<p>Why divide by the channel\'s usual views?</p>', opts: ['So the model learns about the video, not just the channel\'s size', 'To make the numbers whole', 'Because YouTube requires it', 'So that no video can go viral'], a: 0, why: 'Otherwise "is this MrBeast?" would explain most of the result.' },
    { id: '10f', q: '<p>The model predicts −1 for a channel that usually gets 50,000 views. How many views is that?</p>', a: ['25000', '25,000', '25k'], why: '2⁻¹ = 0.5, and half of 50,000 is 25,000.' },
  ] },

{ id: 11, title: 'Build the whole predictor', goal: 'Join every piece: split, scale, ridge, a neural network and a fair comparison.', ex: 'ex11',
  np: [['np.isnan(Y)', 'True where a value is missing'], ['~known', '"not": swaps True and False'], ['np.where(known, error, 0)', 'error where known is True, otherwise 0'], ['np.nanmean(v)', 'average that skips missing values'], ['np.abs(v)', 'removes minus signs'], ['known.sum()', 'how many are True'], ['slice(0, 14)', 'the 0:14 part of v[0:14], stored in a variable'], ['out[:, 0] = v', 'fills in column 0']],
  parts: [
    { h: 'The whole pipeline', b: `<ol><li><b>Split by time.</b> Oldest 70% to train, next 15% to validate, newest 15% to test.</li><li><b>Scale</b> every part with the training mean and standard deviation.</li><li><b>Baseline 1:</b> always predict 0, meaning "normal for this channel".</li><li><b>Baseline 2:</b> ridge, with λ chosen on validation.</li><li><b>MLP:</b> trained with mini-batches, stopped early using validation.</li><li><b>Test once,</b> with the same error measure for all three.</li></ol><p>You have already met each step. The exercise joins them, with the longer parts filled in for you.</p>` },
    { h: 'One network, three answers', b: `<p>Your target now has three columns: 1 hour, 24 hours and 7 days. The only change to the network is that the output layer has three units, so <code>W2</code> has shape (hidden, 3).</p><p>All three outputs share the hidden layer. What it learns about 1 hour can help with 7 days.</p>` },
    { h: 'Missing targets', b: `<p>A video uploaded yesterday has no 7-day result yet. Dropping the whole row would waste its 1-hour and 24-hour results.</p><p>Instead, <b>mask</b> it: set the error to 0 wherever the target is missing. A zero signal means no learning from that number, and the rest of the row still counts.</p>
<p>Handle it before the gradients. One <code>nan</code> in the signal would spread through <code>@</code> and turn your weights into <code>nan</code>.</p>` },
    { h: 'Reading the results', b: `<p>The error is in log₂ units. An error of 1 means you were off by a factor of 2: you said 100,000 and it got 50,000 or 200,000. An error of 0.5 is a factor of about 1.4.</p>
<p>In the exercise, the MLP wins easily. That is because the invented data contains an interaction and a curve: evening uploads help shorts but hurt long videos, and titles work best at a middle length. Plain ridge can see neither.</p><p>Real videos will be noisier, and ridge may win. If you suspect an interaction, you can also add that column to ridge by hand, as in BT1101.</p>` },
    { h: 'From here to your real videos', b: `<ol><li>Load the collector's CSV files with pandas.</li><li>Use <code>views_at</code> from exercise 10 to estimate views at 1, 24 and 168 hours.</li><li>Turn them into log₂ targets, using only the channel's earlier videos.</li><li>Build features you know at upload time.</li><li>Replace <code>make_videos()</code> with your data. The rest stays the same.</li><li>Rewrite the network in PyTorch, using lesson 9.</li></ol>` },
  ],
  qs: [
    { id: '11a', q: '<p>A video has its 1-hour and 24-hour results, but is only 3 days old. What should you do with its missing 7-day target?</p>', opts: ['Set that error to 0 and keep the rest of the row', 'Fill it with 0 as the target', 'Delete the whole row', 'Use the 24-hour value instead'], a: 0, why: 'Using 0 as the <i>target</i> would tell the model that the video did normally, which nobody knows yet. Masking the <i>error</i> says nothing either way.' },
    { id: '11b', q: '<p>The hidden layer has 16 units and there are 3 outputs. How many numbers are in the output layer, with biases?</p>', a: ['51'], why: '16 × 3 weights + 3 biases = 51.' },
    { id: '11c', q: '<p>Your prediction is 1.0 too high, in log₂ units. You predicted 80,000 views. How many did it get?</p>', a: ['40000', '40,000', '40k'], why: 'One log₂ unit is a factor of 2, so the real figure is half of 80,000.' },
    { id: '11d', q: '<p>What should you use to choose λ for ridge and the stopping point for the MLP?</p>', opts: ['The validation set, for both', 'The test set, for both', 'The training set, for both', 'Validation for the MLP and test for ridge'], a: 0, why: 'Both are choices. The test set stays untouched so that the final comparison is fair.' },
    { id: '11e', q: '<p>On your real data, the MLP beats ridge on validation but loses on test. What is the most sensible conclusion?</p>', opts: ['There is no solid evidence that the MLP is better, so use ridge for now', 'Use the MLP, because validation matters more', 'Keep changing the MLP until it wins on test', 'The test set is broken'], a: 0, why: 'Changing the model until it wins on test makes that score meaningless. Collect more videos, then compare again on new ones.' },
  ] },
];
