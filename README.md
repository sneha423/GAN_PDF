Learning PDF of Transformed NO₂ Using GAN
This project learns the probability density of a transformed NO₂ variable using a 1D Generative Adversarial Network (GAN) on the India Air Quality dataset.

Objective
Use NO₂ concentration x from data.csv.

Transform 
x to z using a roll‑number–parameterized non‑linear function.

Train a GAN on samples of z only (no parametric PDF assumed).

Approximate the PDF p(z) from generator samples via histogram/KDE.

Transformation
For roll number 
r
a_r=0.5(r mod 7)
b_r=0.3(r mod 5+1)
z=T_r(x)=x+a_r*sin(b_r*x)
These parameters are computed in code and printed for reporting.

GAN Setup
Generator: MLP, input ϵ two hidden layers (64 units, LeakyReLU), 1D output zf

Discriminator: MLP, input 1D z, two hidden layers (64 units, LeakyReLU), sigmoid output (real/fake probability).

Training: Binary cross‑entropy loss, Adam optimizer, real samples = transformed 

PDF Estimation
After training, sample many zf from the generator.

Estimate p(z) from zf using:

Histogram density, and/or

Gaussian Kernel Density Estimation (scipy.stats.gaussian_kde).

Plot:

Real z histogram vs GAN‑based p(z)

Histogram of generated samples zf
