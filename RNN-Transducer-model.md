## Usage
Model has not yet been tested in real training. There is some complicated stuff with the way loss is implemented and I'm not sure I used it correctly. Requires testing.

Model requires warprnnt loss from https://github.com/HawkAaron/warp-transducer. Compile the model according to guideline and install tensorflow bindings. 

**LOSS ONLY WORKS FOR TENSORFLOW 2.0**. It means that training a model is only possible with tf2.0.

## Model inputs
```
# Create model under CPU scope and avoid OOM, errors during concatenation
# a large distributed model.
# Define input tensor [batch, time, features]
input_tensor = layers.Input([max_seq_length, input_dim], name='features')
labels = tf.keras.Input(shape=[max_seq_length], dtype=tf.int32, name='labels')
# Having 1 element vector is required to save and load model in non nightly tensorflow
# https://github.com/tensorflow/tensorflow/issues/35446.
feature_lengths = tf.keras.Input(shape=[1], dtype=tf.int32, name='feature_lengths')
label_lengths = tf.keras.Input(shape=[1], dtype=tf.int32, name='label_lengths')
```
Model has 4 inputs because it is required to pass sequence lengths into loss. Loss is invoked in standard keras fit loop so we can't pass numpy arrays and it is required that there are placeholders for these lengths somewhere. That's why model has to have 4 inputs. For tflite or inference model lengths can be removed.

## Creating model
Honestly, code is pretty self explanatory. Please read the function signature.

## convert_tflite=True
This flag limits sequence length to 50 (subject to change) for both input sequeces and removes to inputs used only during training.

## Inference
Inference also requires custom beam search because at each step model has to be called since previous characters have changed. It is not implemented yet.