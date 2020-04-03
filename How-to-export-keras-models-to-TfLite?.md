## Tensorflow version

**All conversions should be carried out with tensorflow version 2.1**. Otherwise experimental converter, which solves most of the problems, will not be present.

## Example
```python 
# Get model specifically created for TfLite export
model = asr.model.get_deepspeech2(
    input_dim=160,
    output_dim=29,
    rnn_units=800,
    is_mixed_precision=False,
    convert_tflite=True
)

# Create exporter object passing keras model with random weights and checkpoint to load them from
exporter = KerasTfLiteExporter(model, './checkpoint/model.tf', skip_on_load_fail=True)
# You can set any parameters on exporter object they will be assigned to inner Tensorflow Converter object
exporter.experimental_new_converter = True
exporter.allow_custom_ops = True
# Specify where to put tflite file
exporter.export('./model.tflite')
```

## How to make special models for tflite converter?

There are several requirements for models viable for conversion:
* Every shape except for batch size has to be fixed.
* Model should not explicitly use tf.cond/tf.while_loop/etc. However, dynamic rnns are allowed in tflite with newer versions of tensorflow. They take advantage of implementing whole rnn block as one composite operation avoiding explicit while loop.
* If you have any problems try enabling newer converter version
```python
exporter.experimental_new_converter = True
```
* If you still have problems with unsupported operations you can include them into your binary file. It will increase binary size and the implementation you included may not be optimized for smartphone. Be careful with this option.
```python
exporter.allow_custom_ops = True
```

## What if I have trained model with unsupported architecture?

If your model can be changed without changing weights you can use newly created model with trained checkpoint from unsupported architecture. The only requirement is that weight tensors have the same name. It is possible because converter loads weights into model with utils.load_weights(...). The function loads weights by name and by default throws error if it can't find any weight.
