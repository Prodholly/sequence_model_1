# sequence_model_1

this is my homework 3 submission for APM 527, Deep Neural Networks, Spring 2026. i cover three exercises across two notebooks, starting with n-gram language models and then moving into recurrent neural networks, both from scratch.



## assignment overview

the assignment is split into two notebooks covering exercises 1, 2 and 3.

**exercise 1** covers n-gram language models using plato's republic as the corpus. i tokenize the text, build a unigram and bigram model and compute the perplexity of the bigram.

**exercise 2** covers a vanilla RNN with hidden states in 2D. i first compute a forward pass manually using given matrices on the input sequence "hello", then i numerically find new matrices using pytorch optimization so that the same input produces the reversed prediction "olleh".

**exercise 3** illustrates the vanishing and exploding gradient problem in vanilla RNNs. instead of computing gradients directly, i study how a small perturbation in the input propagates to the output after 30 time steps, and i use the spectral properties of the recurrence matrix R to explain the behavior.



## project structure

```
sequence_model_1/
├── notebooks/
│   ├── HW3_Emmanuel_Adeloju.ipynb         exercise 1, n-gram models
│   └── HW3_Emmanuel_Adeloju_Ex2_3.ipynb   exercises 2 and 3, RNNs
├── plots/
│   ├── ex2a_forward_pass.png
│   ├── ex2b_learned_matrices.png
│   ├── ex3b_perturbation.png
│   ├── ex3c_vanishing.png
│   └── ex3_extra.png
├── data/
│   └── data_HW3_Plato_Republic.txt
├── .gitignore
├── requirements.txt
└── README.md
```



## exercise 1, n-gram models

i load and tokenize plato's republic, convert everything to lowercase, then build a unigram to find the most frequent long words and a bigram to compute conditional probabilities. i compute the perplexity of the bigram model over the full corpus.

notebook: [HW3_Emmanuel_Adeloju.ipynb](notebooks/HW3_Emmanuel_Adeloju.ipynb)



## exercise 2, recurrent neural networks

### part a, forward pass

i implement the vanilla RNN equations:

$$h_t = \tanh(R h_{t-1} + A x_t), \quad y_t = B h_t$$

using the given matrices A, R, B and the input "hello" with $h_0 = (0,0)$. i compute the outputs $y_1, \ldots, y_5$ and identify the predicted character at each step as the argmax of the output vector.

![forward pass](plots/ex2a_forward_pass.png)

the three panels show the hidden state trajectory, the raw output heatmap with the predicted letter highlighted, and the softmax probabilities at each time step. the network predicts "hello" from the input "hello", acting essentially as an identity map with these particular matrices.

### part b, learning matrices for "olleh"

i use pytorch with Adam optimizer and cross-entropy loss to numerically find matrices A, R, B such that the RNN predicts "olleh" from the input "hello". the key challenge is that steps 3 and 4 both receive the same input "l" but must produce different outputs, so the hidden state must carry positional context through R.

![learned matrices](plots/ex2b_learned_matrices.png)

the training loss drops several orders of magnitude and the softmax probabilities concentrate cleanly on the correct target letter at each step.



## exercise 3, vanishing and exploding gradients

rather than computing gradients of a loss, i study how a small perturbation in $x_1$ propagates to $y_{30}$ with $x_2 = \cdots = x_{30} = 0$ and $h_0 = 0$. the key bound from the chain rule is:

$$\|D_{x_1} y_t\| \leq \|B\| \cdot \left(\prod_{k=1}^{t} |\sigma'(R h_{k-1} + A x_k)|_\infty\right) \cdot \|R\|^t \cdot \|A\|$$

the matrix R has eigenvalues $\lambda = 1.5$ and $\lambda = -0.5$, with eigenvectors $[1,-1]/\sqrt{2}$ and $[1,1]/\sqrt{2}$ respectively.

### part b, exploding perturbation

the perturbation $x_1^\varepsilon = (\varepsilon, -\varepsilon)$ aligns with the eigenvector of R with eigenvalue 1.5. since $\sigma'(0) = 1$ near the origin, the product of $\sigma'$ terms stays close to 1 and the $\|R\|^{30}$ factor dominates, amplifying the perturbation by $1.5^{29} \approx 1.3 \times 10^5$.

![perturbation b](plots/ex3b_perturbation.png)

the log-log slope is approximately 1, confirming linear scaling with a very large constant, which is the exploding gradient effect.

### part c, vanishing perturbation from saturation

with $x_1 = (2, 1)$, the tanh function saturates at the first step so $\sigma'(h_1) \approx 0.07$. the cumulative product of $\sigma'$ terms collapses to nearly zero, overpowering the $\|R\|^{30}$ growth and making the perturbation effect negligible regardless of $\varepsilon$.

![vanishing c](plots/ex3c_vanishing.png)

### extra, eigenvector direction matters

the perturbation $x_1^\varepsilon = (\varepsilon, \varepsilon)$ aligns with the eigenvector of R with eigenvalue $-0.5$. after 29 applications of R the magnitude shrinks by $0.5^{29} \approx 1.9 \times 10^{-9}$, making the effect completely invisible. for a general perturbation $(\varepsilon, \delta)$ with $\varepsilon \neq \delta$, the exploding component dominates and the effect is large.

![extra](plots/ex3_extra.png)



## how to run

install dependencies:

```bash
pip install -r requirements.txt
```

launch jupyter:

```bash
jupyter notebook
```

then open either notebook from the `notebooks/` folder. the plots will be saved automatically to the `plots/` folder when you run the cells.



## course

APM 527, Deep Neural Networks, Spring 2026