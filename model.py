"""
model.py
--------
Builds the EfficientNetB0-based classification model with:
  * EfficientNetB0 (ImageNet weights) as backbone
  * Custom GlobalAveragePooling → Dense → Dropout → softmax head
  * Two-phase training helpers:
      - freeze_backbone()   → Phase 1 (train head only)
      - unfreeze_backbone() → Phase 2 (fine-tune top layers)
"""

import tensorflow as tf
import keras
from keras import layers, Model, regularizers, optimizers
from keras.applications import EfficientNetB0
import config


# -------------------------------------------------------------
# Augmentation layer
# -------------------------------------------------------------

def get_augmentation_layer() -> layers.Layer:
    """
    Returns a Keras Sequential model (used as a single layer) containing 
    standard augmentations. It operates on the GPU/CPU after the Input layer.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=config.SEED),
            layers.RandomRotation(config.ROTATION_FACTOR, seed=config.SEED),
            layers.RandomZoom(config.ZOOM_FACTOR, seed=config.SEED),
            layers.RandomTranslation(
                height_factor=config.TRANSLATION_FACTOR,
                width_factor=config.TRANSLATION_FACTOR,
                seed=config.SEED,
            ),
            layers.RandomContrast(config.CONTRAST_FACTOR, seed=config.SEED),
        ],
        name="augmentation",
    )


# -------------------------------------------------------------
# Model builder
# -------------------------------------------------------------

def build_model(num_classes: int = config.NUM_CLASSES) -> Model:
    """
    Construct the full classification model.

    Architecture
    ------------
    Input (224×224×3)
      ↓
    Augmentation
      ↓
    EfficientNetB0 (ImageNet, frozen initially)
      ↓
    GlobalAveragePooling2D
      ↓
    BatchNormalization
      ↓
    Dense(256, relu, L2)
      ↓
    Dropout(DROPOUT_RATE)
      ↓
    Dense(128, relu, L2)
      ↓
    Dropout(DROPOUT_RATE * 0.5)
      ↓
    Dense(num_classes, softmax)

    Returns
    -------
    Compiled Keras Model ready for Phase-1 training.
    """
    l2 = regularizers.l2(config.L2_FACTOR)

    # -- Input & augmentation -----------------------------------
    inputs = layers.Input(shape=config.IMG_SHAPE, name="input_image")
    
    # Keras 3 recommends putting augmentation as the first layer inside the model
    # for best cross-backend (TensorFlow/PyTorch/JAX) compatibility.
    x = get_augmentation_layer()(inputs)

    # EfficientNetB0's own rescaling/normalisation is built-in
    backbone = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
    )
    backbone.trainable = False   # Freeze for Phase 1

    # -- Classification head ------------------------------------
    x = backbone.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_head")(x)

    x = layers.Dense(256, activation="relu", kernel_regularizer=l2, name="dense_1")(x)
    x = layers.Dropout(config.DROPOUT_RATE, name="dropout_1")(x)

    x = layers.Dense(128, activation="relu", kernel_regularizer=l2, name="dense_2")(x)
    x = layers.Dropout(config.DROPOUT_RATE * 0.5, name="dropout_2")(x)

    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="LungDiseaseClassifier")
    return model


# -------------------------------------------------------------
# Phase-control helpers
# -------------------------------------------------------------

def freeze_backbone(model: Model) -> None:
    """Freeze the EfficientNetB0 backbone (Phase 1 setup)."""
    backbone = model.get_layer("efficientnetb0")
    backbone.trainable = False
    print(f"  Backbone frozen → trainable params: {_count_trainable(model):,}")


def unfreeze_backbone(model: Model) -> None:
    """
    Unfreeze backbone layers from config.FINE_TUNE_AT onwards (Phase 2 setup).
    Earlier layers keep their ImageNet weights frozen to preserve low-level features.
    """
    backbone = model.get_layer("efficientnetb0")
    backbone.trainable = True

    # Re-freeze all layers before the fine-tune cut-off
    for layer in backbone.layers[: config.FINE_TUNE_AT]:
        layer.trainable = False

    print(
        f"  Backbone partially unfrozen (from layer {config.FINE_TUNE_AT}) "
        f"→ trainable params: {_count_trainable(model):,}"
    )


# -------------------------------------------------------------
# Compilation helpers
# -------------------------------------------------------------

def compile_model(model: Model, learning_rate: float) -> None:
    """
    Compile *model* in-place with Adam, label-smoothed CategoricalCrossentropy,
    and standard metrics.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=config.LABEL_SMOOTHING
        ),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(multi_label=False, name="auc"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )


def get_phase1_model() -> Model:
    """Build + compile model for Phase-1 training (frozen backbone)."""
    model = build_model()
    compile_model(model, learning_rate=config.PHASE1_LR)
    print("\n[Model] Phase-1 model built & compiled.")
    model.summary(line_length=100)
    return model


def prepare_phase2(model: Model) -> None:
    """
    Transition an existing model from Phase 1 → Phase 2 in-place:
    partially unfreeze backbone and recompile with a lower learning rate.
    """
    unfreeze_backbone(model)
    compile_model(model, learning_rate=config.PHASE2_LR)
    print("\n[Model] Phase-2 recompilation done (fine-tune mode).")


# -------------------------------------------------------------
# Utility
# -------------------------------------------------------------

def _count_trainable(model: Model) -> int:
    return int(sum(tf.size(w).numpy() for w in model.trainable_weights))
Commit at 2025-12-17T02:56:34.668741
Commit at 2026-01-15T06:03:23.167565
Commit at 2025-08-09T13:45:32.513488
Commit at 2026-03-08T05:23:33.920601
Commit at 2026-04-16T01:56:59.371895
Commit at 2025-06-27T08:54:58.776818
Commit at 2026-03-28T19:30:43.117276
Commit at 2026-04-22T00:27:53.475997
Commit at 2025-06-26T11:12:45.844877
Commit at 2025-12-29T16:16:13.204059
Commit at 2025-12-06T10:33:21.557306
Commit at 2026-03-21T07:30:38.920680
Commit at 2026-04-02T21:27:54.266151
Commit at 2025-11-09T10:55:05.617780
Commit at 2026-03-21T11:38:04.069117
Commit at 2026-03-26T07:57:37.426664
Commit at 2026-06-07T18:35:01.768141
Commit at 2025-06-25T11:32:20.115122
Commit at 2026-02-27T12:07:03.465171
Commit at 2025-10-22T10:33:21.808585
Commit at 2026-05-18T19:24:33.155676
Commit at 2025-07-08T04:59:16.514930
Commit at 2025-09-06T21:18:11.851393
Commit at 2025-07-15T03:01:27.195902
Commit at 2026-01-15T16:21:57.552605
Commit at 2026-01-28T04:28:00.899063
Commit at 2026-03-31T14:08:14.236576
Commit at 2026-02-23T21:49:47.586924
Commit at 2026-05-28T10:13:56.932103
Commit at 2026-01-14T14:39:46.285708
Commit at 2026-01-17T09:46:17.630575
Commit at 2025-11-21T19:20:11.980325
Commit at 2025-11-28T17:44:27.334030
Commit at 2025-09-02T03:46:13.850301
Commit at 2026-01-24T15:26:37.201520
Commit at 2026-05-26T23:11:23.548437
Commit at 2025-11-03T05:34:03.885502
Commit at 2026-02-07T06:02:53.255910
Commit at 2026-01-11T03:13:48.611526
Commit at 2026-04-04T19:44:46.029485
Commit at 2025-12-20T06:57:57.394194
Commit at 2026-05-30T11:43:39.777314
Commit at 2026-01-07T13:30:51.131001
Commit at 2026-01-02T20:47:31.483650
Commit at 2025-08-25T03:55:43.832130
Commit at 2026-03-28T16:05:37.190251
Commit at 2026-04-22T01:50:09.541354
Commit at 2025-10-29T21:53:10.890308
Commit at 2025-10-31T22:48:38.244205
Commit at 2026-02-03T12:47:25.604488
Commit at 2025-09-08T11:12:22.942586
Commit at 2025-11-26T23:38:53.310663
Commit at 2025-12-19T22:52:06.673626
Commit at 2026-04-12T18:31:27.033859
Commit at 2026-05-09T03:19:39.386532
Commit at 2026-04-23T17:18:01.745464
Commit at 2025-12-17T10:39:15.091684
Commit at 2025-12-06T15:28:07.438449
Commit at 2026-02-25T04:42:02.796847
Commit at 2026-01-15T01:00:18.164220
Commit at 2026-05-25T19:34:10.526384
Commit at 2026-02-25T15:10:18.897617
Commit at 2026-05-25T02:33:41.257195
Commit at 2025-11-27T06:39:40.701094
Commit at 2025-08-19T07:07:32.072655
Commit at 2025-08-18T06:54:34.448359
Commit at 2026-05-04T02:15:58.888639
Commit at 2025-07-08T01:14:09.292459
Commit at 2026-03-14T06:10:31.750893
Commit at 2026-05-20T18:22:18.137719
Commit at 2026-01-31T15:41:28.547945
Commit at 2026-01-30T16:13:40.998419
Commit at 2026-06-11T08:58:45.702097
Commit at 2026-01-05T00:42:27.093142
Commit at 2025-12-16T12:00:58.468986
Commit at 2025-08-16T09:44:29.834087
Commit at 2026-04-17T02:06:48.190415
Commit at 2026-06-03T07:19:17.577293
Commit at 2026-01-02T04:03:48.953276
Commit at 2025-07-19T18:11:26.443427
Commit at 2025-12-01T06:30:29.816590
Commit at 2025-12-28T22:59:32.281577
Commit at 2025-12-27T12:01:16.656858
Commit at 2026-03-11T20:18:40.037125
Commit at 2026-01-30T04:10:07.427730
Commit at 2026-03-02T19:27:48.801742
Commit at 2025-12-07T06:41:27.306390
Commit at 2026-04-05T14:51:43.676478
Commit at 2025-09-19T07:07:53.062549
Commit at 2026-01-26T07:45:27.442636
Commit at 2025-09-26T05:09:49.842085
Commit at 2025-12-20T04:22:12.259206
Commit at 2026-02-11T02:01:47.665951
Commit at 2026-03-08T11:01:22.100840
Commit at 2025-09-08T17:17:27.509448
Commit at 2025-12-12T20:40:47.920016
Commit at 2025-09-25T01:49:20.344531
Commit at 2025-12-15T20:59:43.754589
Commit at 2026-05-17T13:14:46.313988
Commit at 2025-12-06T03:40:43.912367
Commit at 2026-05-20T01:51:38.303142
Commit at 2025-09-02T01:28:11.702493
Commit at 2025-07-14T15:35:00.100427
Commit at 2026-02-21T16:31:18.534816
Commit at 2025-07-26T02:03:02.960253
Commit at 2026-01-23T09:35:06.433065
Commit at 2026-03-10T04:25:24.850093
Commit at 2025-09-19T04:55:45.284483
Commit at 2026-02-08T17:22:16.699031
Commit at 2025-11-25T00:18:15.383172
Commit at 2026-04-24T00:25:18.854422
Commit at 2026-03-13T00:26:51.363611
Commit at 2025-09-25T09:53:29.844362
Commit at 2025-08-06T04:24:54.313609
Commit at 2026-01-03T15:22:45.754887
Commit at 2026-02-03T07:10:07.237719
Commit at 2025-08-31T19:02:59.729969
Commit at 2025-09-26T16:11:50.142913
Commit at 2025-10-08T00:56:05.681686
Commit at 2025-09-11T14:46:02.220192
Commit at 2025-09-13T20:18:48.732070
Commit at 2026-05-30T15:05:03.203152
Commit at 2025-08-06T13:59:30.668953
Commit at 2026-01-08T03:11:20.169307
Commit at 2026-05-14T00:06:39.616412
Commit at 2025-09-30T23:46:28.108050
Commit at 2026-02-03T16:13:44.584479
Commit at 2025-11-29T07:09:02.056226
Commit at 2026-03-26T06:23:29.469316
Commit at 2025-11-30T15:22:20.875531
Commit at 2025-12-03T01:18:05.276824
Commit at 2026-03-11T22:04:15.685586
Commit at 2026-03-25T13:18:13.067047
Commit at 2026-02-17T08:32:45.468890
Commit at 2026-05-13T03:31:17.862535
Commit at 2025-07-02T21:23:47.272111
Commit at 2026-01-21T02:22:16.644988
Commit at 2026-05-09T02:16:18.111427
Commit at 2025-07-19T18:42:39.483221
Commit at 2025-09-29T13:07:07.886889
Commit at 2025-11-09T18:45:09.280985
Commit at 2026-05-11T10:17:04.654935
Commit at 2026-03-01T06:09:21.110223
Commit at 2025-07-24T02:36:54.530660
Commit at 2025-10-10T14:32:21.957243
Commit at 2025-08-17T04:01:03.360912
Commit at 2025-09-01T23:53:18.745774
Commit at 2026-02-09T08:57:49.201368
Commit at 2025-07-07T12:45:26.645153
Commit at 2025-06-12T15:45:41.093387
Commit at 2025-12-03T01:28:44.645884
Commit at 2025-09-17T13:05:36.078160
Commit at 2025-06-28T12:31:28.514987
Commit at 2025-09-24T08:24:02.915085
Commit at 2025-08-20T06:54:57.327674
Commit at 2025-06-17T11:14:28.761062
Commit at 2026-03-29T07:17:57.197770
Commit at 2025-07-27T18:01:09.619824
Commit at 2025-07-07T15:43:39.070454
Commit at 2025-11-27T08:36:31.510735
Commit at 2025-09-27T02:53:04.920010
Commit at 2025-08-23T03:58:47.361396
Commit at 2025-11-18T19:36:07.794670
Commit at 2025-10-21T17:48:51.217526
Commit at 2026-01-08T13:09:39.632767
Commit at 2026-02-06T02:54:38.073633
Commit at 2025-09-27T02:31:34.492495
Commit at 2025-12-13T07:45:26.939311
Commit at 2025-10-25T06:16:26.358143
Commit at 2025-10-13T13:19:02.775690
Commit at 2025-08-31T04:41:41.184814
Commit at 2026-01-23T05:22:37.588755
Commit at 2025-07-31T08:42:48.038199
Commit at 2026-04-10T00:53:35.487798
Commit at 2025-07-21T10:04:43.896701
Commit at 2026-04-05T19:11:12.313669
Commit at 2026-02-15T22:22:26.726725
Commit at 2025-09-01T09:26:30.153608
Commit at 2026-04-12T04:12:48.619883
Commit at 2026-04-16T01:19:52.037697
Commit at 2026-01-15T14:03:06.445597
Commit at 2026-06-07T20:54:48.898575
Commit at 2025-11-25T13:17:30.305352
Commit at 2025-12-20T04:39:27.699319
Commit at 2026-05-17T04:08:21.155476
Commit at 2025-10-06T03:20:15.602502
Commit at 2026-01-14T16:44:05.011285
Commit at 2025-11-20T22:12:54.472176
Commit at 2026-03-02T16:24:50.860897
Commit at 2025-09-09T08:02:47.275932
Commit at 2025-07-11T07:44:01.680192
Commit at 2025-12-10T14:42:24.064969
Commit at 2026-05-07T20:26:37.480354
Commit at 2025-10-29T10:32:24.894201
Commit at 2025-07-13T09:12:03.306910
Commit at 2026-06-05T17:12:30.730072
Commit at 2026-04-03T23:39:10.147881
Commit at 2025-10-16T10:13:09.604514
Commit at 2025-12-03T01:31:28.010319
Commit at 2026-05-24T22:12:03.630915
Commit at 2026-01-02T00:00:57.011856
Commit at 2026-02-27T21:02:28.423756
Commit at 2026-01-10T03:53:15.795174
Commit at 2025-09-26T07:45:10.171793
Commit at 2025-10-23T03:32:32.596355
Commit at 2025-11-18T10:01:11.985014
Commit at 2026-06-03T12:40:06.779778
Commit at 2026-05-22T04:25:44.159497
Commit at 2026-05-31T05:43:03.514102
Commit at 2026-06-08T17:59:42.867447
Commit at 2025-10-06T17:31:53.208762
Commit at 2026-01-03T03:11:27.584419
Commit at 2026-05-04T22:34:44.939534
Commit at 2026-04-26T07:27:56.289100
Commit at 2026-03-20T04:29:16.645252
Commit at 2025-10-23T17:27:56.988955
Commit at 2026-05-04T11:59:30.331774
Commit at 2026-02-23T01:55:32.693891
Commit at 2026-04-18T07:24:57.045188
Commit at 2026-04-13T11:14:04.393203
Commit at 2025-10-18T17:35:24.900924
Commit at 2026-02-03T13:13:54.242386
Commit at 2025-10-06T11:54:09.592864
Commit at 2025-09-21T23:26:03.946260
Commit at 2026-02-05T21:42:40.298665
Commit at 2025-12-21T05:47:44.736417
Commit at 2026-03-28T01:06:18.100759
Commit at 2026-06-11T15:54:47.466964
Commit at 2025-08-19T04:01:04.823451
Commit at 2025-10-01T23:05:45.189840
Commit at 2025-07-11T06:05:25.532155
Commit at 2025-08-16T23:22:31.877764
Commit at 2026-02-10T17:31:12.227329
Commit at 2025-06-30T23:09:12.572798
Commit at 2025-10-09T23:45:41.922071
Commit at 2026-05-28T23:30:23.278003
Commit at 2026-03-15T04:35:32.638185
Commit at 2025-10-22T22:53:13.981555
Commit at 2025-10-12T19:00:50.332748
Commit at 2026-04-08T05:32:38.691033
Commit at 2026-02-14T06:45:28.042199
Commit at 2025-12-29T09:40:00.381488
Commit at 2025-07-01T06:14:08.736210
Commit at 2026-02-03T04:24:39.100224
Commit at 2025-09-30T10:08:57.454172
Commit at 2026-06-09T08:48:29.806372
Commit at 2026-05-17T18:22:04.164314
Commit at 2025-11-04T05:50:07.513183
Commit at 2026-02-02T23:02:38.858393
Commit at 2026-03-12T12:59:09.222944
Commit at 2025-10-20T23:55:38.571024
Commit at 2026-05-18T15:26:24.919222
Commit at 2025-11-21T04:45:16.328787
Commit at 2026-03-14T04:21:36.694671
Commit at 2025-06-17T16:58:10.054144
Commit at 2026-03-08T00:34:18.431218
Commit at 2025-11-02T21:44:53.797675
Commit at 2025-12-31T07:49:01.166832
Commit at 2026-04-15T11:59:51.515284
Commit at 2026-01-26T18:46:27.891863
Commit at 2025-09-27T06:59:31.241440
Commit at 2025-12-07T22:58:47.600527
Commit at 2025-07-18T14:54:45.983789
Commit at 2025-11-03T02:59:43.351570
Commit at 2025-11-06T03:17:57.704651
Commit at 2026-05-05T07:48:33.058542
Commit at 2026-05-06T02:31:46.444054
Commit at 2025-12-06T06:23:03.818135
Commit at 2025-10-25T21:23:27.171886
Commit at 2025-08-15T20:47:08.514303
Commit at 2025-11-30T09:15:01.869485
Commit at 2025-06-22T14:06:17.231561
Commit at 2026-01-26T13:29:58.607060
Commit at 2026-05-31T09:38:08.969780
Commit at 2026-04-27T14:59:56.358481
Commit at 2025-10-28T15:35:48.747156
Commit at 2025-06-22T06:20:24.110314
Commit at 2026-05-14T07:30:45.496868
Commit at 2026-05-07T01:12:16.861660
Commit at 2026-04-28T08:05:13.247718
Commit at 2026-03-19T11:24:46.638901
Commit at 2026-04-24T21:42:43.047911
Commit at 2026-03-05T19:24:51.445518
Commit at 2025-10-09T17:00:58.840155
Commit at 2025-11-21T17:21:01.217634
Commit at 2026-01-04T23:42:10.625239
Commit at 2026-03-13T15:50:06.004955
Commit at 2025-09-15T14:38:48.425218
Commit at 2025-11-01T12:48:52.872409
Commit at 2026-03-07T17:49:41.370121
Commit at 2026-03-16T07:00:38.920288
Commit at 2025-11-17T06:11:47.463647
Commit at 2026-03-06T12:05:30.944193
Commit at 2026-01-12T09:45:50.439800
Commit at 2025-12-09T16:53:44.921691
Commit at 2025-07-15T13:37:29.322772
Commit at 2025-09-05T14:16:57.769924
Commit at 2026-02-26T19:08:41.227318
Commit at 2025-08-16T19:14:19.664509
Commit at 2025-07-13T11:23:38.399638
Commit at 2025-07-07T04:42:43.810139
Commit at 2025-10-01T23:34:28.257034
Commit at 2026-01-05T14:17:13.680400
Commit at 2026-05-13T09:54:39.115970
Commit at 2025-11-09T12:22:18.520173
Commit at 2026-04-17T03:23:19.898372
Commit at 2026-05-20T04:32:34.272518
Commit at 2025-12-12T08:45:45.661638
Commit at 2025-11-23T22:23:41.071726
Commit at 2026-03-06T01:56:10.462093
Commit at 2025-12-06T23:31:48.826111
Commit at 2026-02-04T00:50:48.286924
Commit at 2025-09-04T05:59:56.704622
Commit at 2025-07-08T00:34:21.120513
Commit at 2026-01-03T14:05:42.547541
Commit at 2025-07-26T04:56:00.931592
Commit at 2026-02-25T14:36:14.343099
Commit at 2026-05-23T14:45:42.777406
Commit at 2025-11-24T05:35:21.180920
Commit at 2025-09-16T19:52:29.609696
Commit at 2025-07-04T15:03:08.014856
Commit at 2026-01-24T11:47:22.423824
Commit at 2025-10-12T14:04:33.847665
Commit at 2026-04-07T12:56:58.259152
Commit at 2025-12-30T17:19:46.671444
Commit at 2025-07-20T13:25:29.093865
Commit at 2025-09-09T09:08:46.472133
Commit at 2025-12-03T11:15:01.867624
Commit at 2026-04-17T11:59:21.257120
Commit at 2025-09-09T18:24:23.657121
Commit at 2026-05-10T19:32:16.274248
Commit at 2025-12-20T01:16:50.692936
Commit at 2025-12-25T02:54:59.111078
Commit at 2026-03-16T12:22:40.514211
Commit at 2026-04-29T20:01:14.898623
Commit at 2026-05-16T00:45:09.278915
Commit at 2026-04-20T13:35:03.670678
Commit at 2026-04-12T12:27:18.107173
Commit at 2026-01-12T04:36:43.518290
Commit at 2026-03-12T05:00:10.912201
Commit at 2025-07-19T04:10:40.380170
Commit at 2025-11-08T03:23:38.817905
Commit at 2026-06-06T14:32:46.222484
Commit at 2025-12-08T12:59:49.680864
Commit at 2025-11-15T02:22:49.090249
Commit at 2025-11-19T19:48:36.528102
Commit at 2026-03-09T19:34:11.980785
Commit at 2026-05-31T09:50:17.394483
Commit at 2026-02-25T03:29:45.864423
Commit at 2025-07-09T09:00:51.389175
Commit at 2025-12-26T00:29:23.831607
Commit at 2026-06-03T04:37:37.276679
Commit at 2025-11-08T14:45:45.778624
Commit at 2026-03-13T02:51:14.290770
Commit at 2026-03-08T01:40:55.727773
Commit at 2026-04-17T09:12:09.220162
Commit at 2025-07-06T13:07:11.712001
Commit at 2025-07-12T05:11:49.144950
Commit at 2026-04-26T00:29:51.644148
Commit at 2025-07-16T19:13:50.150933
Commit at 2025-07-07T01:05:18.576073
Commit at 2026-02-10T09:01:52.064453
Commit at 2025-10-01T14:47:59.573625
Commit at 2025-10-30T22:18:27.085395
Commit at 2026-02-19T23:44:16.569495
Commit at 2026-06-01T00:25:39.004170
Commit at 2026-01-08T01:47:28.456773
Commit at 2026-04-23T23:29:46.881052
Commit at 2025-09-28T12:49:19.318173
Commit at 2025-11-06T07:06:58.747884
Commit at 2026-01-28T02:58:33.159188
Commit at 2025-11-08T10:38:28.596568
Commit at 2026-05-23T06:31:26.053463
Commit at 2025-09-26T00:06:41.480310
Commit at 2026-01-14T20:16:07.859433
Commit at 2026-05-05T15:40:09.260682
Commit at 2025-07-24T23:35:49.660874
Commit at 2025-09-14T03:52:45.059914
Commit at 2026-03-20T10:10:52.484733
Commit at 2025-07-12T23:10:46.951977
Commit at 2026-03-11T00:31:35.389426
Commit at 2026-03-05T19:11:46.833346
Commit at 2025-10-13T23:50:17.257178
Commit at 2026-04-28T06:04:19.680772
Commit at 2025-11-07T15:27:47.069585
Commit at 2025-12-29T18:58:12.460949
Commit at 2025-09-29T15:22:30.930605
Commit at 2025-12-25T23:19:14.338471
Commit at 2026-03-02T10:49:22.738117
Commit at 2026-04-26T22:52:16.141587
Commit at 2025-09-03T10:15:06.556408
Commit at 2026-01-20T23:32:38.959300
Commit at 2025-11-03T18:27:11.374962
Commit at 2025-09-10T00:57:27.809337
Commit at 2026-03-08T15:44:14.203890
Commit at 2025-09-15T23:55:00.606905
Commit at 2025-09-06T11:10:00.081844
Commit at 2026-04-07T10:26:42.490137
Commit at 2026-01-20T02:27:16.888409
Commit at 2025-11-30T10:16:21.575910
Commit at 2025-11-23T13:12:32.090456
Commit at 2026-04-20T00:23:16.554282
Commit at 2026-04-01T04:01:44.015929
Commit at 2026-05-06T07:17:43.444261
Commit at 2026-05-27T12:57:13.870931
Commit at 2026-02-24T09:51:07.296137
Commit at 2025-07-30T07:44:22.670681
Commit at 2025-12-08T22:12:23.102919
Commit at 2026-04-01T17:58:13.551601
Commit at 2025-07-25T11:38:17.007964
Commit at 2025-11-22T11:04:32.383056
Commit at 2026-03-24T05:56:35.840236
Commit at 2026-02-16T19:22:42.246127
Commit at 2026-03-14T06:07:06.693772
Commit at 2026-02-22T02:29:57.118005
Commit at 2025-10-28T12:07:06.538712
Commit at 2026-03-02T19:23:10.943122
Commit at 2025-06-16T15:11:42.309559
Commit at 2025-10-17T20:34:30.667715
Commit at 2025-10-28T22:23:00.022851
Commit at 2025-11-12T11:30:40.391777
Commit at 2025-06-16T15:02:22.757111
Commit at 2025-12-12T08:37:06.120496
Commit at 2025-09-09T13:59:08.484917
Commit at 2025-11-30T05:19:41.846464
Commit at 2026-01-05T01:30:59.218723
Commit at 2026-03-02T03:48:49.575330
Commit at 2025-10-25T17:38:23.953949
Commit at 2025-11-29T04:15:51.388871
Commit at 2025-10-01T20:15:55.852155
Commit at 2025-12-09T01:39:56.259414
Commit at 2025-07-08T18:16:06.693039
Commit at 2026-05-05T03:54:57.090757
Commit at 2026-02-28T11:38:53.517934
Commit at 2026-03-27T11:05:57.942408
Commit at 2026-06-05T13:38:09.401640
Commit at 2025-07-23T14:56:27.811632
Commit at 2025-10-31T22:44:07.231740
Commit at 2025-12-09T13:52:32.860403
Commit at 2026-01-02T21:53:13.274622
Commit at 2026-02-14T13:01:38.632132
Commit at 2025-08-07T02:57:09.076881
Commit at 2026-02-25T05:42:13.458166
Commit at 2025-09-30T15:28:40.898818
Commit at 2025-09-30T17:38:35.315948
Commit at 2025-10-16T18:19:29.746898
Commit at 2026-05-22T16:42:17.168804
Commit at 2025-09-07T01:18:37.597585
Commit at 2026-05-14T05:32:12.033452
Commit at 2025-12-06T06:48:18.450513
Commit at 2026-04-21T20:59:57.853517
Commit at 2026-01-30T05:28:08.265466
Commit at 2026-01-03T10:03:33.630377
Commit at 2025-12-11T06:34:33.028832
Commit at 2025-10-12T17:21:31.415648
Commit at 2026-01-05T11:26:49.817245
Commit at 2025-11-30T22:45:58.234323
Commit at 2026-02-21T12:30:02.659050
Commit at 2025-06-24T19:07:21.076007
Commit at 2025-09-15T16:02:50.495883
Commit at 2025-09-04T05:42:55.912597
Commit at 2026-04-09T16:53:37.331991
Commit at 2026-02-05T10:43:32.782971
