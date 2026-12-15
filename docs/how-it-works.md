# How it works

This page explains the idea behind the project without assuming you know machine learning.

## 1. What problem are we solving?

You have an image with a part missing: a scratched photo, a torn scan, a digit with its bottom half
cut off. We want to fill in the missing part so the result looks believable and matches what's still
there. This is called **image reconstruction** or **inpainting**.

A naive fix, like filling the hole with the average colour, just gives you a grey blob. To do better,
the computer needs to know what images of this kind *usually look like*. That's what the GAN learns.

## 2. Step one: teach a model what the images look like (the GAN)

A **GAN** (Generative Adversarial Network) is two neural networks trained against each other:

| Network | Input | Output | Its goal |
|---|---|---|---|
| **Generator** (G) | 100 random numbers, called the *latent vector* `z` | a 28x28 image | make images the discriminator can't tell from real ones |
| **Discriminator** (D) | a 28x28 image | one score: real or fake? | catch the generator's fakes |

Think of a forger (G) and an art inspector (D). Each training step:

1. D looks at a batch of real images and a batch of G's fakes, and gets a little better at telling them apart.
2. G gets feedback from D on its fakes and gets a little better at fooling D.

After a few thousand rounds, G turns *any* random `z` into a plausible digit (or shirt, or shoe).
You can think of `z` as a **recipe**: change the 100 numbers a little and the image changes a little.

**DCGAN** (Deep *Convolutional* GAN) just means both networks are built from convolution layers,
which are good at images. The layer details are in [`dcgan_inpaint/models.py`](../dcgan_inpaint/models.py).

## 3. Step two: reconstruct by searching for the right recipe

Once G is trained we freeze it. To repair a damaged image `y` with a mask `M`
(1 = pixel we still have, 0 = missing), we look for the recipe `z` whose image `G(z)` fits best:

```
loss(z) = contextual(z) + λ · perceptual(z)

contextual(z) = sum over pixels of  W · |G(z) − y|      (does it match what we can see?)
perceptual(z) = −log D(G(z))                            (does it look real?)
```

- **Contextual loss** compares the generated image with the damaged one, but only on the pixels we
  know. `W` is an importance weight: a known pixel right next to the hole gets more weight than one in
  a far corner, because it tells us most about what the hole should contain. That's the paper's
  choice (`--weighting importance`). On these small 28x28 images, giving every visible pixel the
  same weight scored better, so that's the default (`--weighting uniform`).
- **Perceptual loss** asks the discriminator whether `G(z)` looks real, so the search doesn't settle
  on a smudge that happens to match the edges. `λ` (default 0.003) keeps this term small.

We find a good `z` with gradient descent, the same tool used for training, except now we change the
*input* `z` and keep the network weights fixed. Because the search can get stuck, we start from
several random recipes per image (`--restarts`, default 8) and keep the one with the lowest loss.

Finally we keep every pixel we already had and take only the hole from `G(z)`:

```
result = M · y + (1 − M) · G(z)
```

The code for this is [`dcgan_inpaint/inpaint.py`](../dcgan_inpaint/inpaint.py).

## 4. Limits

- The model can only fill in things that look like its training data. An MNIST model will turn
  anything into a digit.
- Images are 28x28 grayscale. Bigger, colour images (faces, scenes) need a bigger network, a GPU and
  much longer training, but the method is the same.
- The seam between kept pixels and filled pixels can be visible. The paper uses Poisson blending to
  smooth it; this project keeps the simple paste.

## Further reading

- Radford, Metz, Chintala. *Unsupervised Representation Learning with Deep Convolutional GANs* (DCGAN), 2015. [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)
- Yeh et al. *Semantic Image Inpainting with Deep Generative Models*, CVPR 2017. [arXiv:1607.07539](https://arxiv.org/abs/1607.07539)
