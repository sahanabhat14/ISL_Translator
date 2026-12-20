"""Serializable hand-relative features; raw 30x126 input remains compatible."""
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="ISL")
class CanonicalHandFeatures(tf.keras.layers.Layer):
    def call(self, inputs):
        points = tf.reshape(inputs, (-1, 30, 2, 21, 3))
        visible = tf.reduce_any(tf.not_equal(points, 0.), axis=(-2, -1))
        mask = tf.cast(visible, points.dtype)
        wrist = points[:, :, :, 0, :]
        palm = tf.norm(points[:, :, :, 9, :2] - wrist[:, :, :, :2], axis=-1)
        scale = tf.reduce_sum(palm * mask, axis=(1, 2)) / tf.maximum(tf.reduce_sum(mask, axis=(1, 2)), 1.)
        scale = tf.maximum(scale, .015)
        # Per-hand articulation plus the joint trajectory retains movement and
        # inter-hand geometry without depending on absolute image location/size.
        shape = (points - wrist[:, :, :, None, :]) / scale[:, None, None, None, None]
        shape *= mask[:, :, :, None, None]
        center = tf.reduce_sum(wrist * mask[:, :, :, None], axis=(1, 2)) / tf.maximum(
            tf.reduce_sum(mask, axis=(1, 2))[:, None], 1.)
        trajectory = (wrist - center[:, None, None, :]) / scale[:, None, None, None]
        trajectory *= mask[:, :, :, None]
        return tf.concat([tf.reshape(shape, (-1, 30, 126)),
                          tf.reshape(trajectory, (-1, 30, 6)), mask], axis=-1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 30, 134)
