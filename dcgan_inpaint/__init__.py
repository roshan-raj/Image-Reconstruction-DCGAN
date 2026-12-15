"""Image reconstruction (inpainting) with a DCGAN.

Train a DCGAN on small grayscale images, then fill in missing parts of an
image by searching the generator's latent space for the picture that best
matches the pixels you still have (Yeh et al., 2017).
"""

import os

# Keras 3 can run on several backends; this project uses TensorFlow.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

__version__ = "2.0.0"
