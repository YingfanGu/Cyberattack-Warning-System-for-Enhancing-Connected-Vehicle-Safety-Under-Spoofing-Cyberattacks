import os
import sys


def main():
    import numpy as np
    import tensorflow as tf

    # ensure repo root is on sys.path so `src` is importable
    # when running this script directly
    repo_root = os.path.dirname(os.path.dirname(__file__))
    sys.path.insert(0, repo_root)

    from src.caca.gan import make_generator_model, make_discriminator_model, GAN

    print("TF version", tf.__version__)

    batch = 2
    n_steps_in = 3
    feature_size = 4
    output_dim = 1

    generator = make_generator_model(n_steps_in, output_dim, feature_size)
    discriminator = make_discriminator_model()
    opt = {"lr": 0.001, "epoch": 1, "bs": 2}
    gan = GAN(generator, discriminator, opt)

    real_x = tf.constant(
        np.random.randn(batch, n_steps_in, feature_size).astype(np.float32)
    )
    real_y = tf.constant(np.random.randn(batch, output_dim).astype(np.float32))
    yc = tf.constant(np.random.randn(batch, n_steps_in, 1).astype(np.float32))

    print("calling train_step")
    real_y_out, generated_data, losses = gan.train_step(real_x, real_y, yc)
    print("done", losses)


if __name__ == "__main__":
    main()
