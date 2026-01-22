"""GAN model and training utilities extracted from legacy scripts.

This module provides `make_generator_model`, `make_discriminator_model`, and
the `GAN` training class. Importing this module does not execute training.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import GRU, Dense, Flatten, Conv1D, LeakyReLU
from sklearn.metrics import mean_squared_error


def make_generator_model(
    input_dim: int, output_dim: int, feature_size: int
) -> tf.keras.models.Model:
    model = Sequential()
    model.add(
        GRU(
            units=1024,
            return_sequences=True,
            input_shape=(input_dim, feature_size),
            recurrent_dropout=0.2,
        )
    )
    model.add(GRU(units=512, return_sequences=True, recurrent_dropout=0.2))
    model.add(GRU(units=256, recurrent_dropout=0.2))
    model.add(Dense(128))
    model.add(Dense(64))
    model.add(Dense(units=output_dim))
    return model


def make_discriminator_model() -> tf.keras.models.Model:
    cnn_net = Sequential()
    cnn_net.add(
        Conv1D(
            32,
            input_shape=(4, 1),
            kernel_size=3,
            strides=2,
            padding="same",
            activation=LeakyReLU(alpha=0.01),
        )
    )
    cnn_net.add(
        Conv1D(
            64,
            kernel_size=5,
            strides=2,
            padding="same",
            activation=LeakyReLU(alpha=0.01),
        )
    )
    cnn_net.add(
        Conv1D(
            128,
            kernel_size=5,
            strides=2,
            padding="same",
            activation=LeakyReLU(alpha=0.01),
        )
    )
    cnn_net.add(Flatten())
    cnn_net.add(Dense(220, use_bias=False))
    cnn_net.add(LeakyReLU())
    cnn_net.add(Dense(220, use_bias=False, activation="relu"))
    cnn_net.add(Dense(1, activation="sigmoid"))
    return cnn_net


class GAN:
    def __init__(
        self,
        generator: tf.keras.Model,
        discriminator: tf.keras.Model,
        opt: Dict[str, Any],
        checkpoint_dir: str = "../training_checkpoints",
    ):
        self.opt = opt
        self.lr = opt.get("lr", 0.0002)
        self.generator = generator
        self.discriminator = discriminator
        # Discriminator uses a sigmoid activation on the final layer in the
        # legacy architecture, so use from_logits=False to avoid warnings.
        self.cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        self.generator_optimizer = tf.keras.optimizers.Adam(learning_rate=self.lr)
        self.discriminator_optimizer = tf.keras.optimizers.Adam(learning_rate=self.lr)
        self.batch_size = int(opt.get("bs", 128))
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_prefix = os.path.join(self.checkpoint_dir, "ckpt")
        self.checkpoint = tf.train.Checkpoint(
            generator_optimizer=self.generator_optimizer,
            discriminator_optimizer=self.discriminator_optimizer,
            generator=self.generator,
            discriminator=self.discriminator,
        )

    def discriminator_loss(self, real_output, fake_output):
        real_loss = self.cross_entropy(tf.ones_like(real_output), real_output)
        fake_loss = self.cross_entropy(tf.zeros_like(fake_output), fake_output)
        return real_loss + fake_loss

    def generator_loss(self, fake_output):
        return self.cross_entropy(tf.ones_like(fake_output), fake_output)

    @tf.function
    def train_step(self, real_x, real_y, yc):
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            generated_data = self.generator(real_x, training=True)
            generated_data_reshape = tf.reshape(
                generated_data, [generated_data.shape[0], generated_data.shape[1], 1]
            )
            # Ensure consistent dtypes before concatenation
            target_dtype = yc.dtype
            generated_cast = tf.cast(generated_data_reshape, target_dtype)
            real_y_reshape = tf.reshape(real_y, [real_y.shape[0], real_y.shape[1], 1])
            real_cast = tf.cast(real_y_reshape, target_dtype)
            d_fake_input = tf.concat([generated_cast, yc], axis=1)
            d_real_input = tf.concat([real_cast, yc], axis=1)

            real_output = self.discriminator(d_real_input, training=True)
            fake_output = self.discriminator(d_fake_input, training=True)

            gen_loss = self.generator_loss(fake_output)
            disc_loss = self.discriminator_loss(real_output, fake_output)

        gradients_of_generator = gen_tape.gradient(
            gen_loss, self.generator.trainable_variables
        )
        gradients_of_discriminator = disc_tape.gradient(
            disc_loss, self.discriminator.trainable_variables
        )

        self.generator_optimizer.apply_gradients(
            zip(gradients_of_generator, self.generator.trainable_variables)
        )
        self.discriminator_optimizer.apply_gradients(
            zip(gradients_of_discriminator, self.discriminator.trainable_variables)
        )
        return real_y, generated_data, {"d_loss": disc_loss, "g_loss": gen_loss}

    def train(self, real_x, real_y, yc, opt: Dict[str, Any]):
        """Train for a number of epochs and return results.

        Returns a tuple (Predicted_price, Real_price, RMSPE).
        """
        train_hist = {"D_losses": [], "G_losses": [], "per_epoch_times": []}
        epochs = int(opt.get("epoch", 100))
        Predicted_price = []
        Real_price = []

        for epoch in range(epochs):
            real_price, fake_price, loss = self.train_step(real_x, real_y, yc)
            train_hist["D_losses"].append(loss["d_loss"].numpy())
            train_hist["G_losses"].append(loss["g_loss"].numpy())
            Predicted_price.append(fake_price.numpy())
            Real_price.append(real_price.numpy())
            if (epoch + 1) % 500 == 0:
                # save model and checkpoint
                try:
                    self.generator.save(f"gen_model_epoch_{epoch+1}.h5")
                    os.makedirs(self.checkpoint_dir, exist_ok=True)
                    self.checkpoint.save(
                        file_prefix=self.checkpoint_prefix + f"-{epoch}"
                    )
                except Exception:
                    pass

        Predicted_price = np.array(Predicted_price)
        Predicted_price = Predicted_price.reshape(
            Predicted_price.shape[1], Predicted_price.shape[2]
        )
        Real_price = np.array(Real_price)
        Real_price = Real_price.reshape(Real_price.shape[1], Real_price.shape[2])

        rmspe = np.sqrt(mean_squared_error(Real_price, Predicted_price)) / np.mean(
            Real_price
        )
        return Predicted_price, Real_price, rmspe


__all__ = ["make_generator_model", "make_discriminator_model", "GAN"]
