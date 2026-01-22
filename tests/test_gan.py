import numpy as np
import tensorflow as tf

from src.caca.gan import make_generator_model, make_discriminator_model, GAN


def test_gan_train_step_smoke():
    # small synthetic shapes
    batch = 2
    n_steps_in = 3
    feature_size = 4
    output_dim = 1

    # build models
    generator = make_generator_model(n_steps_in, output_dim, feature_size)
    discriminator = make_discriminator_model()
    opt = {"lr": 0.001, "epoch": 1, "bs": 2}
    gan = GAN(generator, discriminator, opt)

    # synthetic data
    real_x = tf.constant(
        np.random.randn(batch, n_steps_in, feature_size).astype(np.float32)
    )
    real_y = tf.constant(np.random.randn(batch, output_dim).astype(np.float32))
    # yc should have shape (batch, n_steps_in, 1) so that concatenation with
    # real_y_reshape (1 step) yields the expected Conv1D input length (4).
    yc = tf.constant(np.random.randn(batch, n_steps_in, 1).astype(np.float32))

    # run a single train_step
    real_y_out, generated_data, losses = gan.train_step(real_x, real_y, yc)

    assert "d_loss" in losses and "g_loss" in losses
    assert generated_data is not None
    assert real_y_out.shape[0] == batch
