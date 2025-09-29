let’s do a concrete, numeric step-by-step walk-through with 2 features and 10 rows, showing exactly how pred = sigmoid(x·w + b), the gradients, and one weight update are computed.

I'll use this small example dataset (10 rows, 2 features).
(We start with weights = [0, 0], bias = 0, and learning rate = 0.1.)

X (rows: 1..10)            y
[1,  2]    -> 0
[2,  1]    -> 0
[3,  1]    -> 0
[4,  3]    -> 1
[5,  4]    -> 1
[6,  5]    -> 1
[7,  6]    -> 1
[8,  7]    -> 1
[9,  2]    -> 0
[10, 9]    -> 1

# 1) Initialization

weights = [0.0, 0.0]
bias = 0.0
learning_rate = 0.1
n = 10 (samples)

# 2) Forward linear step: 
## 𝑧 = 𝑋 𝑤 + 𝑏

Since weights and bias are zero, every row's linear score is:
z = 0 for each sample
z = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

# 3) Sigmoid → predicted probabilities

Sigmoid: 
## σ(z) = 1 / (1 + e^(−z))
 For z = 0:

pred = 0.5 for every sample
pred = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]


# 4) Error per sample: difference = pred - y

Compute per row:

Row1:  0.5 - 0 = 0.5
Row2:  0.5 - 0 = 0.5
Row3:  0.5 - 0 = 0.5
Row4:  0.5 - 1 = -0.5
Row5:  0.5 - 1 = -0.5
Row6:  0.5 - 1 = -0.5
Row7:  0.5 - 1 = -0.5
Row8:  0.5 - 1 = -0.5
Row9:  0.5 - 0 = 0.5
Row10: 0.5 - 1 = -0.5

difference = [0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.5, -0.5]

Sum of differences = 0.5+0.5+0.5-0.5-0.5-0.5-0.5-0.5+0.5-0.5 = -1.0

# 5) Gradient for bias (gradient_b)

We use the mean of differences:
gradient_b = (sum of differences) / n = (-1.0) / 10 = -0.1

# 6) Gradients for weights (gradient_w) — per feature

Standard (correct) formula used in most implementations:
## gradient_w = n1^⊤(difference)

Compute the contribution for feature 1 (x1 · diff), step by step:
1 * 0.5   =  0.5    → cumulative 0.5
2 * 0.5   =  1.0    → cumulative 1.5
3 * 0.5   =  1.5    → cumulative 3.0
4 * -0.5  = -2.0    → cumulative 1.0
5 * -0.5  = -2.5    → cumulative -1.5
6 * -0.5  = -3.0    → cumulative -4.5
7 * -0.5  = -3.5    → cumulative -8.0
8 * -0.5  = -4.0    → cumulative -12.0
9 * 0.5   =  4.5    → cumulative -7.5
10 * -0.5 = -5.0    → cumulative -12.5

Sum for feature1 = -12.5
Mean (divide by n=10) → grad_w1 = -12.5 / 10 = -1.25

Now feature 2 (x2 · diff):

2 * 0.5   =  1.0    → cum 1.0
1 * 0.5   =  0.5    → cum 1.5
1 * 0.5   =  0.5    → cum 2.0
3 * -0.5  = -1.5    → cum 0.5
4 * -0.5  = -2.0    → cum -1.5
5 * -0.5  = -2.5    → cum -4.0
6 * -0.5  = -3.0    → cum -7.0
7 * -0.5  = -3.5    → cum -10.5
2 * 0.5   =  1.0    → cum -9.5
9 * -0.5  = -4.5    → cum -14.0

Sum for feature2 = -14.0
Mean → grad_w2 = -14.0 / 10 = -1.4
So the gradient vector (mean) is:
grad_w = [-1.25, -1.4]
grad_b = -0.1

### Note: some implementations (or a small bug) might use the raw sums (-12.5, -14.0) instead of the mean. Standard practice divides by n to get averages; above we used averages.

# 7) Update weights and bias (one gradient-descent step)

## Update rule: w := w - lr * grad_w, b := b - lr * grad_b
With lr = 0.1:

w1_new = 0 - 0.1 * (-1.25) = 0 + 0.125 = 0.125
w2_new = 0 - 0.1 * (-1.4)  = 0 + 0.14  = 0.14
bias_new = 0 - 0.1 * (-0.1) = 0 + 0.01  = 0.01

So new parameters:
weights = [0.125, 0.14]
bias = 0.01

(If using lr=0.01 — as in your code — the updates would be 10× smaller:
w ≈ [0.0125, 0.014], b = 0.001.)

# 8) One forward pass with updated parameters (to see effect)

Compute new linear scores z_new = X · weights + bias (showing a few):
Row1: z1 = 0.125*1 + 0.14*2 + 0.01 = 0.125 + 0.28 + 0.01 = 0.415
Row2: z2 = 0.125*2 + 0.14*1 + 0.01 = 0.25 + 0.14 + 0.01 = 0.40
Row3: z3 = 0.125*3 + 0.14*1 + 0.01 = 0.375 + 0.14 + 0.01 = 0.525
...
All z_new values (for all 10 rows):
z_new = [0.415, 0.40, 0.525, 0.93, 1.195, 1.46, 1.725, 1.99, 1.415, 2.52]

Apply sigmoid to each to get updated probabilities pred_new:

pred_new ≈ [0.602286, 0.598688, 0.628316, 0.717075, 0.767634,
            0.811533, 0.848772, 0.879743, 0.804553, 0.925532]

So many probabilities increased (toward 1). Whether that’s "better" depends on true labels — overall loss decreased (see next).

# 9) Loss check (binary cross-entropy)

Initial predictions (all 0.5) gave loss = 0.693147 (that's −log(0.5) average).
After this update the loss (BCE) becomes ≈ 0.563254.
Loss decreased by about 0.1299 in this single update → we’ve moved in the right direction overall.

# 10) Interpretation / takeaways

The gradients tell how each feature contributes to prediction error. Here both gradients are negative → increasing both weights (they went positive) causes predicted probabilities to increase.

One update step rarely fixes all samples at once — you run many epochs to converge.

Learning rate matters: larger lr → bigger jumps (might overshoot); smaller lr → slower but steadier learning.

Use averaging (divide by n) for the gradients (standard); if you instead use the raw sums your updates will be n times larger (usually not desired unless you adapt learning rate accordingly).
