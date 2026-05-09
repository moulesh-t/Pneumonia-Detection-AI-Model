import tensorflow as tf

def build_model():
    input = tf.keras.Input(shape=(224,224,1))
    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(input)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    label = tf.keras.layers.Dense(1, activation='sigmoid')(x)
    severity = tf.keras.layers.Dense(1, activation='linear')(x)
    model = tf.keras.Model(inputs=input, outputs=[label,severity])
    return model

